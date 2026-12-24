export async function onRequest(context) {
    const { request, env } = context;

    try {
        const incoming = new URL(request.url);
        const target = new URL(env.RENDER_BACKEND_URL);

        target.pathname = incoming.pathname;
        target.search = incoming.search;

        const headers = new Headers(request.headers);
        headers.delete("host");

        const response = await fetch(target.toString(), {
            method: request.method,
            headers,
            body: ["GET", "HEAD"].includes(request.method)
                ? undefined
                : request.body,
            redirect: "manual",
            cache: "no-store"
        });

        const contentType =
            response.headers.get("content-type") || "";

        if (contentType.includes("text/html")) {
            return Response.json(
                { detail: "AI backend is starting. Please try again shortly." },
                {
                    status: 503,
                    headers: {
                        "Retry-After": "5",
                        "Cache-Control": "no-store"
                    }
                }
            );
        }

        const responseHeaders = new Headers(response.headers);
        responseHeaders.set("Cache-Control", "no-store");

        return new Response(response.body, {
            status: response.status,
            headers: responseHeaders
        });

    } catch {
        return Response.json(
            { detail: "Backend temporarily unavailable." },
            { status: 503 }
        );
    }
}