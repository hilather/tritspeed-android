package com.thinkoff.tensorfold;

import android.content.Context;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * tritspeed Connect API (based on TensorFold Connect): OpenAI-compatible, on 127.0.0.1 only
 * (or Wi-Fi LAN while Server mode is on). Supports reasoning_effort (returning reasoning_content),
 * DRY parameters (dry_multiplier, dry_allowed_length), and AGPL §13 source_url in /v1/models.
 * Web tools and phone tools remain disabled for API callers.
 */
final class ConnectServer {
    static final int PORT = 8765;
    static final String MODEL_ID = "qwen4-35b-a3b-heretic";
    /** A caller may ask for replies up to the thinking-high cap (8192); the prompt is fitted next to it (EngineSetup). */
    static final int DEFAULT_REPLY_TOKENS = 768, MAX_REPLY_TOKENS = EngineSetup.THINK_HIGH_MAX_REPLY;
    private static final String TAG = "tritspeedConnect";

    private final Context app;
    private ServerSocket socket;
    private Thread acceptor;
    private boolean onNetwork;

    /** Answers given and the speed of the last one, for Server mode's notification. */
    static volatile int served;
    static volatile double lastTokensPerSecond;
    /** Called after each answer (Server mode updates its notification). */
    volatile Runnable onServed;

    ConnectServer(Context c) { app = c.getApplicationContext(); }

    synchronized boolean running() { return socket != null && !socket.isClosed(); }

    /** Listens on 127.0.0.1 only, or also on the phone's network addresses while Server mode is on. */
    synchronized void start(boolean network) throws IOException {
        if (running() && onNetwork == network) return;
        stop();
        onNetwork = network;
        ServerSocket s = new ServerSocket();
        s.setReuseAddress(true);
        s.bind(new java.net.InetSocketAddress(network ? InetAddress.getByName("0.0.0.0") : InetAddress.getByName("127.0.0.1"), PORT), 8);
        socket = s;
        acceptor = new Thread(() -> {
            while (!s.isClosed()) {
                try {
                    Socket client = s.accept();
                    new Thread(() -> serve(client), "tritspeed-connect-call").start();
                } catch (IOException e) {
                    if (!s.isClosed()) Log.w(TAG, "accept: " + e.getMessage());
                }
            }
        }, "tritspeed-connect");
        acceptor.start();
        Log.i(TAG, "listening on " + (network ? "all local addresses" : "127.0.0.1") + ":" + PORT);
    }

    synchronized void stop() {
        if (socket != null) {
            try { socket.close(); } catch (IOException ignored) { }
        }
        socket = null;
    }

    private void serve(Socket client) {
        try (Socket c = client) {
            c.setSoTimeout(15000);
            boolean remote = !c.getInetAddress().isLoopbackAddress();
            if (remote && !(onNetwork && ServerMode.on(app) && ConnectHttp.isLocalNetwork(c.getInetAddress())
                    && ServerMode.arrivedOnLocalNetwork(app, c.getLocalAddress()))) {
                Log.i(TAG, "refused " + c.getInetAddress().getHostAddress() + " on " + c.getLocalAddress().getHostAddress()
                        + ": not from this phone's Wi-Fi network, or Server mode is off");
                return;
            }
            OutputStream out = c.getOutputStream();
            ConnectHttp.Request req;
            try {
                req = ConnectHttp.read(c.getInputStream());
            } catch (ConnectHttp.BadRequest e) {
                out.write(ConnectHttp.error(e.status, "invalid_request_error", e.getMessage()));
                return;
            }
            c.setSoTimeout(0);
            handle(req, out, remote ? c.getInetAddress().getHostAddress() : null);
            out.flush();
        } catch (IOException e) {
            Log.w(TAG, "call: " + e.getMessage());
        }
    }

    /** remoteHost: the calling device's address when the call came over the network (Server mode), else null. */
    private void handle(ConnectHttp.Request req, OutputStream out, String remoteHost) throws IOException {
        if (req.path.equals("/") || req.path.equals("/health")) {
            out.write(ConnectHttp.response(200, "{\"status\":\"ok\",\"service\":" + ConnectHttp.quote(AppInfo.APP_NAME + " Connect")
                    + ",\"source_url\":" + ConnectHttp.quote(AppInfo.SOURCE_URL) + "}"));
            return;
        }
        String pkg;
        if (ServerMode.on(app) && ServerMode.keyMatches(app, req.bearer())) {
            pkg = "server " + (remoteHost == null ? "127.0.0.1" : remoteHost);
        } else {
            pkg = remoteHost == null ? ConnectGrants.packageFor(app, req.bearer()) : null;
        }
        if (pkg == null) {
            out.write(ConnectHttp.error(401, "authentication_error", remoteHost != null
                    ? "Send the key from " + AppInfo.APP_NAME + " > Settings > Server mode as Authorization: Bearer <key>."
                    : "Ask " + AppInfo.APP_NAME + " for access first (action " + AppInfo.ACTION_CONNECT_REQUEST + ") and send the key as Authorization: Bearer <key>."));
            return;
        }
        long created = System.currentTimeMillis() / 1000;
        if (req.path.equals("/v1/models")) {
            if (!req.method.equals("GET")) { out.write(ConnectHttp.error(405, "invalid_request_error", "Method not allowed.")); return; }
            out.write(ConnectHttp.response(200, "{\"object\":\"list\",\"source_url\":" + ConnectHttp.quote(AppInfo.SOURCE_URL)
                    + ",\"license\":\"AGPL-3.0-only\",\"data\":[{\"id\":\"" + MODEL_ID
                    + "\",\"object\":\"model\",\"created\":" + created + ",\"owned_by\":\"tritspeed\",\"source_url\":"
                    + ConnectHttp.quote(AppInfo.SOURCE_URL) + "}]}"));
            return;
        }
        if (req.path.equals("/v1/chat/completions")) {
            if (!req.method.equals("POST")) { out.write(ConnectHttp.error(405, "invalid_request_error", "Method not allowed.")); return; }
            chat(req, out, pkg, created);
            return;
        }
        out.write(ConnectHttp.error(404, "invalid_request_error", "Not found. " + AppInfo.APP_NAME + " Connect has GET /v1/models and POST /v1/chat/completions."));
    }

    private void chat(ConnectHttp.Request req, OutputStream out, String pkg, long created) throws IOException {
        JSONArray messages = new JSONArray();
        int maxTokens;
        boolean stream;
        String reasoningEffort = EngineSetup.EFFORT_OFF;
        Double dryMultiplier = null;
        Integer dryAllowedLength = null;
        Integer thinkReserveOverride = null;
        Double presenceOverride = null;
        try {
            JSONObject body = new JSONObject(req.bodyText());
            JSONArray raw = body.getJSONArray("messages");
            if (raw.length() == 0) throw new IllegalArgumentException("messages must be a non-empty array.");
            for (int i = 0; i < raw.length(); i++) {
                JSONObject m = raw.getJSONObject(i);
                String role = m.getString("role");
                if (role.equals("developer")) role = "system";
                if (!role.equals("system") && !role.equals("user") && !role.equals("assistant")) continue;
                Object content = m.opt("content");
                String text;
                if (content instanceof String) {
                    text = (String) content;
                } else if (content instanceof JSONArray) {
                    StringBuilder b = new StringBuilder();
                    JSONArray parts = (JSONArray) content;
                    for (int k = 0; k < parts.length(); k++) {
                        JSONObject p = parts.getJSONObject(k);
                        if ("text".equals(p.optString("type"))) b.append(p.optString("text"));
                        else if ("image_url".equals(p.optString("type")))
                            throw new IllegalArgumentException("Images are not supported by " + AppInfo.APP_NAME + " Connect yet.");
                    }
                    text = b.toString();
                } else {
                    text = "";
                }
                messages.put(new JSONObject().put("role", role).put("content", text));
            }
            if (messages.length() == 0 || !"user".equals(messages.getJSONObject(messages.length() - 1).getString("role")))
                throw new IllegalArgumentException("The last message must be from the user.");

            if (body.has("reasoning_effort") && !body.isNull("reasoning_effort")) {
                String eff = body.getString("reasoning_effort").trim().toLowerCase(java.util.Locale.ROOT);
                if (!EngineSetup.isValidEffort(eff)) {
                    throw new IllegalArgumentException("reasoning_effort must be one of: off, low, high, xhigh.");
                }
                reasoningEffort = eff;
            }
            if (body.has("dry_multiplier") && !body.isNull("dry_multiplier")) {
                dryMultiplier = EngineSetup.clampDryMultiplier(body.getDouble("dry_multiplier"));
            }
            if (body.has("dry_allowed_length") && !body.isNull("dry_allowed_length")) {
                dryAllowedLength = EngineSetup.clampDryAllowedLength(body.getInt("dry_allowed_length"));
            }
            if (body.has("reasoning_budget_reserve") && !body.isNull("reasoning_budget_reserve")) {
                int r = body.getInt("reasoning_budget_reserve");
                if (r < 0) throw new IllegalArgumentException("reasoning_budget_reserve must be >= 0.");
                thinkReserveOverride = r == 0 ? 0 : Math.min(EngineSetup.MAX_THINK_RESERVE, r);
            } else if (body.has("think_reserve") && !body.isNull("think_reserve")) {
                int r = body.getInt("think_reserve");
                if (r < 0) throw new IllegalArgumentException("think_reserve must be >= 0.");
                thinkReserveOverride = r == 0 ? 0 : Math.min(EngineSetup.MAX_THINK_RESERVE, r);
            }
            if (body.has("presence_penalty") && !body.isNull("presence_penalty")) {
                double p = body.getDouble("presence_penalty");
                if (!Double.isFinite(p) || p < EngineSetup.MIN_PRESENCE_API || p > EngineSetup.MAX_PRESENCE_PENALTY) {
                    throw new IllegalArgumentException("presence_penalty must be between -2.0 and 2.0.");
                }
                presenceOverride = p;
            }

            int defaultTokens = EngineSetup.defaultReplyTokensForEffort(reasoningEffort, false);
            int asked = body.has("max_completion_tokens") ? body.getInt("max_completion_tokens") : body.optInt("max_tokens", defaultTokens);
            maxTokens = Math.max(1, Math.min(asked, MAX_REPLY_TOKENS));
            stream = body.optBoolean("stream", false);
        } catch (Exception e) {
            out.write(ConnectHttp.error(400, "invalid_request_error", e.getMessage() == null ? "Bad request body." : e.getMessage()));
            return;
        }
        String model = EngineSetup.modelPath(app);
        if (!EngineBridge.ready() || model == null || !new java.io.File(model).isDirectory()) {
            out.write(ConnectHttp.error(503, "server_error", "The model is not installed in " + AppInfo.APP_NAME + " yet."));
            return;
        }
        if (ServerMode.tooHot(app)) {
            out.write(ConnectHttp.error(503, "server_error", "The phone is too hot. Try again when it has cooled down."));
            return;
        }
        if (!EngineSetup.gpuChecked(app)) {
            out.write(ConnectHttp.error(503, "server_error",
                    "Open " + AppInfo.APP_NAME + " and ask one question first, so it can check this phone's GPU."));
            return;
        }
        int cfgCtx = EngineSetup.maxCtx(app);
        int capsLimit = EngineBridge.caps(model).maxCtxLimit;
        int ctxOverride = 0;
        int effectiveCtx = cfgCtx;
        if (maxTokens > EngineSetup.MAX_REPLY && cfgCtx < 16384 && capsLimit >= 16384) {
            ctxOverride = 16384;
            effectiveCtx = 16384;
        }
        JSONArray cleaned = ThinkParser.stripThinkingFromHistory(messages);
        JSONArray sent = ChatContext.fit(cleaned, EngineSetup.promptBudget(maxTokens, 0, effectiveCtx, false));
        String id = "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").substring(0, 24);
        StringBuilder rawText = new StringBuilder();
        StringBuilder sentReasoning = new StringBuilder();
        StringBuilder sentContent = new StringBuilder();
        int[] pieces = {0};
        long[] firstPieceNs = {0};
        boolean[] reserveForcedSeen = {false};
        AtomicBoolean gone = new AtomicBoolean(false);
        if (stream) out.write(ConnectHttp.STREAM_HEAD);
        Log.i(TAG, "request from " + pkg + ", " + sent.length() + " messages, max " + maxTokens
                + " tokens, effort=" + reasoningEffort + ", dry=" + dryMultiplier
                + ", reserve=" + thinkReserveOverride + ", presence=" + presenceOverride);
        final int replyTokens = maxTokens;
        final String effFinal = reasoningEffort;
        final Double dryMultFinal = dryMultiplier;
        final Integer dryAllowFinal = dryAllowedLength;
        final int ctxOverrideFinal = ctxOverride;
        final Integer reserveOverrideFinal = thinkReserveOverride;
        final Double presenceOverrideFinal = presenceOverride;
        String effectivePace = EngineSetup.coolMode(app) ? Pace.MODE_COOL : EngineSetup.paceMode(app);
        boolean readPaceAvail = EngineBridge.caps(model).readPace;
        Pace.Monitor paceMonitor = new Pace.Monitor(app, effectivePace, EngineSetup.paceFixedTps(app), readPaceAvail, null);
        paceMonitor.start();
        boolean ran;
        try {
            ran = EngineBridge.tryGenerate(model, sent.toString(),
                    () -> EngineSetup.apply(app, EngineSetup.fastModeOn(app), replyTokens, effFinal,
                            dryMultFinal, dryAllowFinal, ctxOverrideFinal, 0,
                            reserveOverrideFinal, presenceOverrideFinal), delta -> {
                if (gone.get()) return;
                PerfStats.Snapshot liveSnap = EngineBridge.readStats();
                if (liveSnap.reserveForced) reserveForcedSeen[0] = true;
                paceMonitor.observeStats(liveSnap);
                String full = new String(delta, StandardCharsets.UTF_8);
                rawText.setLength(0);
                rawText.append(full);
                if (pieces[0]++ == 0) firstPieceNs[0] = System.nanoTime();
                if (stream) {
                    ThinkParser.State st = ThinkParser.parse(full);
                    String rPiece = st.thinking.startsWith(sentReasoning.toString())
                            ? st.thinking.substring(sentReasoning.length()) : "";
                    String cPiece = st.answer.startsWith(sentContent.toString())
                            ? st.answer.substring(sentContent.length()) : "";
                    if (!rPiece.isEmpty()) {
                        sentReasoning.append(rPiece);
                        try {
                            out.write(ConnectHttp.event(reasoningChunk(id, created, rPiece)));
                            out.flush();
                        } catch (IOException e) {
                            gone.set(true);
                            EngineBridge.stop();
                            return;
                        }
                    }
                    if (!cPiece.isEmpty()) {
                        sentContent.append(cPiece);
                        try {
                            out.write(ConnectHttp.event(chunk(id, created, cPiece, null)));
                            out.flush();
                        } catch (IOException e) {
                            gone.set(true);
                            EngineBridge.stop();
                            return;
                        }
                    }
                }
            });
        } finally {
            paceMonitor.stop();
        }
        if (!ran) {
            String message = "The model is answering another question. Try again in a moment.";
            if (stream) {
                out.write(ConnectHttp.event("{\"error\":{\"message\":" + ConnectHttp.quote(message) + ",\"type\":\"server_error\"}}"));
                out.write(ConnectHttp.DONE);
            } else {
                out.write(ConnectHttp.error(503, "server_error", message));
            }
            return;
        }
        if (pieces[0] > 1) lastTokensPerSecond = (pieces[0] - 1) / ((System.nanoTime() - firstPieceNs[0]) / 1e9);
        served++;
        Runnable r = onServed;
        if (r != null) r.run();
        if (gone.get()) return;
        boolean reserveForced = reserveForcedSeen[0] || EngineBridge.readStats().reserveForced;
        String finish = pieces[0] >= maxTokens ? "length" : "stop";
        if (stream) {
            out.write(ConnectHttp.event(finalChunk(id, created, finish, reserveForced)));
            out.write(ConnectHttp.DONE);
        } else {
            ThinkParser.State st = ThinkParser.parse(rawText.toString());
            StringBuilder msgJson = new StringBuilder();
            msgJson.append("{\"role\":\"assistant\",\"content\":").append(ConnectHttp.quote(st.answer));
            if (st.hasThink && !st.thinking.isEmpty()) {
                msgJson.append(",\"reasoning_content\":").append(ConnectHttp.quote(st.thinking));
            }
            msgJson.append("}");
            String json = "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + created + ",\"model\":\"" + MODEL_ID
                    + "\",\"choices\":[{\"index\":0,\"message\":" + msgJson
                    + ",\"finish_reason\":\"" + finish + "\"}],\"usage\":{\"completion_tokens\":" + pieces[0]
                    + "},\"reserve_forced\":" + reserveForced + "}";
            out.write(ConnectHttp.response(200, json));
        }
        Log.i(TAG, "answered " + pkg + ", " + pieces[0] + " pieces, " + finish + ", reserve_forced=" + reserveForced);
    }

    private static String chunk(String id, long created, String delta, String finish) {
        return "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":\"" + MODEL_ID
                + "\",\"choices\":[{\"index\":0,\"delta\":" + (delta == null ? "{}" : "{\"content\":" + ConnectHttp.quote(delta) + "}")
                + ",\"finish_reason\":" + (finish == null ? "null" : "\"" + finish + "\"") + "}]}";
    }

    private static String finalChunk(String id, long created, String finish, boolean reserveForced) {
        return "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":\"" + MODEL_ID
                + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish
                + "\"}],\"reserve_forced\":" + reserveForced + "}";
    }

    private static String reasoningChunk(String id, long created, String reasoningDelta) {
        return "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created + ",\"model\":\"" + MODEL_ID
                + "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":" + ConnectHttp.quote(reasoningDelta) + "}"
                + ",\"finish_reason\":null}]}";
    }
}
