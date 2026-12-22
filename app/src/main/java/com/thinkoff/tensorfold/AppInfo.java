package com.thinkoff.tensorfold;

/**
 * Fork identity and licence/source metadata (AGPL-3.0 §13 and upstream TRADEMARKS.md compliance).
 */
final class AppInfo {
    private AppInfo() {}

    static final String APP_NAME = "tritspeed";
    static final String APP_ID = "io.hilather.tritspeed";
    static final String SOURCE_URL = "https://github.com/hilather/tritspeed-android";
    static final String USER_AGENT = "tritspeed-Android/0.5";

    static final String ACTION_CONNECT_REQUEST = APP_ID + ".connect.REQUEST_ACCESS";
    static final String ACTION_CONNECT_BIND = APP_ID + ".connect.BIND";
    static final String ACTION_SERVER_START = APP_ID + ".server.START";
    static final String ACTION_SERVER_STOP = APP_ID + ".server.STOP";
    static final String ACTION_DOWNLOAD_START = APP_ID + ".download.START";
    static final String ACTION_DOWNLOAD_PAUSE = APP_ID + ".download.PAUSE";

    static String aboutText(String version, ModelDownloader.Manifest mf) {
        StringBuilder sb = new StringBuilder();
        sb.append(APP_NAME).append(" ").append(version).append("\n\n");
        sb.append("Based on LocalFrontier; uses the TensorFold engine.\n\n");
        sb.append("Source code (AGPL-3.0 §13):\n").append(SOURCE_URL).append("\n\n");
        sb.append("Licences:\n");
        sb.append("• App UI & tools: AGPL-3.0-only (modified fork; see LICENSE and NOTICE)\n");
        sb.append("• TensorFold engine: Apache License 2.0\n");
        sb.append("• PDF text extraction (PDFBox-Android): Apache License 2.0\n");
        sb.append("• Math typesetting (KaTeX): MIT License\n");
        sb.append("• NPU prefill kernels & Connect examples: MIT License\n");
        if (mf != null) {
            sb.append("• Model (").append(mf.name).append("): ").append(mf.licenseName).append("\n");
            if (mf.attribution != null && !mf.attribution.isEmpty()) {
                sb.append("\nModel attribution:\n").append(mf.attribution).append("\n");
            }
        }
        return sb.toString();
    }
}
