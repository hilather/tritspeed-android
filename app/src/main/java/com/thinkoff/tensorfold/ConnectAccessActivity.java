package com.thinkoff.tensorfold;

import android.app.Activity;
import android.app.Dialog;
import android.content.Intent;
import android.graphics.drawable.Drawable;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * tritspeed Connect's permission prompt rendered as a Phosphor OLED smoked-glass bottom sheet.
 * Another app calls startActivityForResult with the action io.hilather.tritspeed.connect.REQUEST_ACCESS;
 * Android tells this screen which app asked (getCallingPackage), and the sheet names that app.
 */
public class ConnectAccessActivity extends Activity {
    static final String EXTRA_KEY = "api_key", EXTRA_BASE_URL = "base_url", EXTRA_MODEL = "model", EXTRA_ERROR = "error";

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        String caller = getCallingPackage();
        if (caller == null || caller.equals(getPackageName())) {
            finishWith(RESULT_CANCELED, new Intent().putExtra(EXTRA_ERROR,
                    "Start this with startActivityForResult, so " + AppInfo.APP_NAME + " can see which app is asking."));
            return;
        }
        String name = ConnectGrants.label(this, caller);
        Drawable icon = null;
        try {
            icon = getPackageManager().getApplicationIcon(caller);
        } catch (Exception ignored) {
            // No icon: the prompt shows the name only.
        }
        boolean installed = EngineSetup.modelPath(this) != null && new java.io.File(EngineSetup.modelPath(this)).isDirectory();
        String message = name + " (" + caller + ") wants to send questions to the model on this phone and get its answers.\n\n"
                + "Everything stays on the phone. You can remove access in " + AppInfo.APP_NAME + " > Tools & Connect > Connected apps."
                + (installed ? "" : "\n\nThe model is not downloaded yet: open " + AppInfo.APP_NAME + " to download it first.");

        LinearLayout headerView = null;
        if (icon != null) {
            headerView = new LinearLayout(this);
            headerView.setOrientation(LinearLayout.HORIZONTAL);
            headerView.setGravity(Gravity.CENTER_VERTICAL);
            headerView.setPadding(PhosphorTheme.dp(this, 12), PhosphorTheme.dp(this, 10),
                    PhosphorTheme.dp(this, 12), PhosphorTheme.dp(this, 10));
            headerView.setBackground(PhosphorTheme.rounded(this, PhosphorTheme.SURFACE_ROW, 14, PhosphorTheme.BORDER_HAIRLINE, 1));
            ImageView iv = new ImageView(this);
            iv.setImageDrawable(icon);
            LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(
                    PhosphorTheme.dp(this, 36), PhosphorTheme.dp(this, 36));
            ilp.setMarginEnd(PhosphorTheme.dp(this, 10));
            headerView.addView(iv, ilp);
            TextView pkg = new TextView(this);
            pkg.setText(name + "\n" + caller);
            pkg.setTextSize(12.5f);
            pkg.setTextColor(PhosphorTheme.TEXT_SOFT);
            headerView.addView(pkg, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }

        final boolean[] decided = {false};
        Dialog sheet = PhosphorTheme.showMessageSheet(
                this,
                "Allow " + name + " to use " + AppInfo.APP_NAME + "?",
                message,
                headerView,
                true,
                PhosphorTheme.SheetAction.ghost("Don't allow", () -> {
                    decided[0] = true;
                    finishWith(RESULT_CANCELED, new Intent().putExtra(EXTRA_ERROR, "denied"));
                }),
                PhosphorTheme.SheetAction.primary("Allow", () -> {
                    decided[0] = true;
                    String key = ConnectGrants.grant(this, caller);
                    finishWith(RESULT_OK, new Intent()
                            .putExtra(EXTRA_KEY, key)
                            .putExtra(EXTRA_BASE_URL, "http://127.0.0.1:" + ConnectServer.PORT + "/v1")
                            .putExtra(EXTRA_MODEL, ConnectServer.MODEL_ID));
                }));
        sheet.setOnDismissListener(d -> {
            if (!decided[0] && !isFinishing()) {
                finishWith(RESULT_CANCELED, new Intent().putExtra(EXTRA_ERROR, "denied"));
            }
        });
    }

    private void finishWith(int code, Intent data) {
        setResult(code, data);
        finish();
    }
}
