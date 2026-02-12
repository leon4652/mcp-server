import { InferenceClient } from '@huggingface/inference'
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { z } from 'zod'

// Create server instance
const server = new McpServer({
    name: 'my-mcp-server',
    version: '1.0.0'
})

server.registerTool(
    'greet',
    {
        description: '이름과 언어를 입력하면 인사말을 반환합니다.',
        inputSchema: z.object({
            name: z.string().describe('인사할 사람의 이름'),
            language: z
                .enum(['ko', 'en'])
                .optional()
                .default('en')
                .describe('인사 언어 (기본값: en)')
        }),
        outputSchema: z.object({
            content: z
                .array(
                    z.object({
                        type: z.literal('text'),
                        text: z.string().describe('인사말')
                    })
                )
                .describe('인사말')
        })
    },
    async ({ name, language }) => {
        const greeting =
            language === 'ko'
                ? `안녕하세요, ${name}님!`
                : `Hey there, ${name}! 👋 Nice to meet you!`

        return {
            content: [
                {
                    type: 'text' as const,
                    text: greeting
                }
            ],
            structuredContent: {
                content: [
                    {
                        type: 'text' as const,
                        text: greeting
                    }
                ]
            }
        }
    }
)

// Nominatim API를 사용한 Geocode 도구
server.registerTool(
    'geocode',
    {
        description:
            '도시 이름이나 주소를 입력하면 Nominatim OpenStreetMap API를 사용해 위도(latitude)와 경도(longitude) 좌표를 반환합니다.',
        inputSchema: z.object({
            address: z.string().describe('검색할 도시 이름 또는 주소')
        }),
        outputSchema: z.object({
            content: z
                .array(
                    z.object({
                        type: z.literal('text'),
                        text: z.string().describe('위도/경도 또는 오류 메시지')
                    })
                )
                .describe('Geocode 결과')
        })
    },
    async ({ address }) => {
        const params = new URLSearchParams({
            q: address,
            format: 'json',
            limit: '1'
        })
        const url = `https://nominatim.openstreetmap.org/search?${params.toString()}`

        const response = await fetch(url, {
            headers: {
                'User-Agent': 'my-mcp-server/1.0 (geocode tool)'
            }
        })

        if (!response.ok) {
            throw new Error(`Nominatim API 오류: ${response.status}`)
        }

        const results = (await response.json()) as Array<{
            lat: string
            lon: string
            display_name?: string
        }>

        if (!results || results.length === 0) {
            return {
                content: [
                    {
                        type: 'text' as const,
                        text: `"${address}"에 대한 결과를 찾을 수 없습니다.`
                    }
                ],
                structuredContent: {
                    content: [
                        {
                            type: 'text' as const,
                            text: `"${address}"에 대한 결과를 찾을 수 없습니다.`
                        }
                    ]
                }
            }
        }

        const { lat, lon, display_name } = results[0]
        const text = `위도: ${lat}, 경도: ${lon}\n${display_name ? `주소: ${display_name}` : ''}`

        return {
            content: [
                {
                    type: 'text' as const,
                    text
                }
            ],
            structuredContent: {
                content: [
                    {
                        type: 'text' as const,
                        text
                    }
                ]
            }
        }
    }
)

// HuggingFace Inference API를 사용한 이미지 생성 도구
server.registerTool(
    'generate-image',
    {
        description:
            'HuggingFace Inference API (FLUX.1-schnell)를 사용해 텍스트 프롬프트에서 이미지를 생성합니다. HF_TOKEN 환경변수 필요.',
        inputSchema: z.object({
            prompt: z.string().describe('이미지 생성 프롬프트'),
            num_inference_steps: z
                .number()
                .int()
                .min(1)
                .max(10)
                .optional()
                .default(4)
                .describe('추론 스텝 수 (1~10, 기본값: 4)')
        }),
        outputSchema: z.object({
            content: z.array(
                z.union([
                    z.object({
                        type: z.literal('text'),
                        text: z.string()
                    }),
                    z.object({
                        type: z.literal('image'),
                        data: z.string(),
                        mimeType: z.string()
                    })
                ])
            )
        })
    },
    async ({ prompt, num_inference_steps }) => {
        const hfToken = process.env.HF_TOKEN

        if (!hfToken) {
            return {
                content: [
                    {
                        type: 'text' as const,
                        text: 'HF_TOKEN 환경변수가 설정되지 않았습니다. HuggingFace에서 토큰을 발급받아 설정해주세요.'
                    }
                ],
                isError: true
            }
        }

        try {
            const client = new InferenceClient(hfToken)
            const imageBlob = await client.textToImage(
                {
                    provider: 'together',
                    model: 'black-forest-labs/FLUX.1-schnell',
                    inputs: prompt,
                    parameters: { num_inference_steps }
                },
                { outputType: 'blob' }
            )

            const arrayBuffer = await imageBlob.arrayBuffer()
            const base64 = Buffer.from(arrayBuffer).toString('base64')
            const mimeType = imageBlob.type || 'image/png'

            return {
                content: [
                    {
                        type: 'image' as const,
                        data: base64,
                        mimeType
                    }
                ],
                structuredContent: {
                    content: [
                        {
                            type: 'image' as const,
                            data: base64,
                            mimeType
                        }
                    ]
                }
            }
        } catch (error) {
            const errorMessage =
                error instanceof Error ? error.message : '이미지 생성 API 호출 중 오류가 발생했습니다.'
            return {
                content: [
                    {
                        type: 'text' as const,
                        text: `이미지 생성 실패: ${errorMessage}`
                    }
                ],
                isError: true
            }
        }
    }
)

// 기본 서버 정보 MCP Resource 추가
const SERVER_INFO_URI = 'mcp://my-mcp-server/server-info'
server.registerResource(
    'server-info',
    SERVER_INFO_URI,
    {
        title: '서버 정보',
        description: 'MCP 서버의 기본 정보(이름, 버전, 제공 도구 목록)를 반환합니다.',
        mimeType: 'application/json'
    },
    async () => {
        const serverInfo = {
            name: 'my-mcp-server',
            version: '1.0.0',
            tools: [
                { name: 'greet', description: '이름과 언어를 입력하면 인사말을 반환합니다.' },
                { name: 'geocode', description: '도시/주소를 입력하면 위도·경도 좌표를 반환합니다.' },
                { name: 'calculator', description: '두 숫자에 대해 사칙연산을 수행합니다.' },
                { name: 'generate-image', description: 'HuggingFace FLUX.1-schnell로 텍스트 프롬프트에서 이미지를 생성합니다.' }
            ],
            resources: [{ name: 'server-info', uri: SERVER_INFO_URI }]
        }

        return {
            contents: [
                {
                    uri: SERVER_INFO_URI,
                    mimeType: 'application/json',
                    text: JSON.stringify(serverInfo, null, 2)
                }
            ]
        }
    }
)

// 계산기 도구 추가
server.registerTool(
    'calculator',
    {
        description: '두 숫자에 대해 add, subtract, multiply, divide 연산을 수행합니다.',
        inputSchema: z.object({
            operation: z
                .enum(['add', 'subtract', 'multiply', 'divide'])
                .describe('수행할 연산 (add, subtract, multiply, divide)'),
            a: z.number().describe('첫 번째 숫자'),
            b: z.number().describe('두 번째 숫자')
        }),
        outputSchema: z.object({
            content: z
                .array(
                    z.object({
                        type: z.literal('text'),
                        text: z.string().describe('계산 결과')
                    })
                )
                .describe('계산 결과')
        })
    },
    async ({ operation, a, b }) => {
        let result: number
        switch (operation) {
            case 'add':
                result = a + b
                break
            case 'subtract':
                result = a - b
                break
            case 'multiply':
                result = a * b
                break
            case 'divide':
                if (b === 0) throw new Error('0으로 나눌 수 없습니다')
                result = a / b
                break
            default:
                throw new Error('지원하지 않는 연산입니다')
        }

        const operationSymbols = {
            add: '+',
            subtract: '-',
            multiply: '×',
            divide: '÷'
        } as const

        const operationSymbol =
            operationSymbols[operation as keyof typeof operationSymbols]
        const text = `${a} ${operationSymbol} ${b} = ${result}`

        return {
            content: [
                {
                    type: 'text' as const,
                    text
                }
            ],
            structuredContent: {
                content: [
                    {
                        type: 'text' as const,
                        text
                    }
                ]
            }
        }
    }
)

server
    .connect(new StdioServerTransport())
    .catch(console.error)
    .then(() => {
        console.log('MCP server started')
    })
