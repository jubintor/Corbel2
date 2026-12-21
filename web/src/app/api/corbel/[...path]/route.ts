import { NextRequest, NextResponse } from "next/server";

const BACKEND_BASE = (
  process.env.CORBEL_BACKEND_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function proxyRequest(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  const { path } = await context.params;
  const targetPath = path.map((seg) => encodeURIComponent(seg)).join("/");
  const search = request.nextUrl.search || "";
  const targetUrl = `${BACKEND_BASE}/${targetPath}${search}`;

  // Forward only safe, non-proxy headers so FastAPI localhost checks (e.g. /auth/dev-token) succeed cleanly.
  const headers = new Headers();
  const auth = request.headers.get("authorization");
  if (auth) headers.set("authorization", auth);
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  const accept = request.headers.get("accept");
  if (accept) headers.set("accept", accept);
  const tenantHeader = request.headers.get("x-corbel-tenant-id");
  if (tenantHeader) headers.set("x-corbel-tenant-id", tenantHeader);

  const method = request.method.toUpperCase();
  const hasBody = !["GET", "HEAD"].includes(method);
  const body = hasBody ? await request.arrayBuffer() : undefined;

  try {
    const upstream = await fetch(targetUrl, {
      method,
      headers,
      body: hasBody && body && body.byteLength > 0 ? body : undefined,
      cache: "no-store",
    });

    const upstreamType = upstream.headers.get("content-type") || "";
    const respHeaders = new Headers();
    if (upstreamType) respHeaders.set("content-type", upstreamType);

    if (upstreamType.includes("text/event-stream") && upstream.body) {
      respHeaders.set("cache-control", "no-cache, no-transform");
      respHeaders.set("x-accel-buffering", "no");
      return new NextResponse(upstream.body, {
        status: upstream.status,
        headers: respHeaders,
      });
    }

    const respBody = await upstream.arrayBuffer();
    return new NextResponse(respBody, {
      status: upstream.status,
      headers: respHeaders,
    });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Failed to reach Corbel FastAPI backend.";
    return NextResponse.json(
      { detail: `Corbel backend unreachable at ${BACKEND_BASE}: ${message}` },
      { status: 502 }
    );
  }
}

export const GET = proxyRequest;
export const POST = proxyRequest;
export const PUT = proxyRequest;
export const PATCH = proxyRequest;
export const DELETE = proxyRequest;
