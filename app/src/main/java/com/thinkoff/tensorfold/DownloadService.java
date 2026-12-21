package com.thinkoff.tensorfold;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.net.wifi.WifiManager;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import java.util.Locale;

/**
 * Runs the model download as a foreground service (type dataSync) so it keeps going with the
 * screen off or the app in the background. Holds a Wi-Fi lock and a partial wake lock while it runs.
 * The activity shows progress through {@link #ui}; the service owns the notification.
 */
public class DownloadService extends Service {

    static final String ACTION_START = AppInfo.ACTION_DOWNLOAD_START;
    static final String ACTION_PAUSE = AppInfo.ACTION_DOWNLOAD_PAUSE;
    static final String ACTION_CANCEL = AppInfo.ACTION_DOWNLOAD_PAUSE + ".CANCEL";
    static final String EXTRA_MODEL_ID = "model_id";
    private static final String CHANNEL = "model_download";
    private static final int NOTIFICATION_ID = 41;

    /** Progress listener of the visible activity, or null. */
    static volatile ModelDownloader.Listener ui;
    private static volatile String activeModelLabel = "";

    private WifiManager.WifiLock wifiLock;
    private PowerManager.WakeLock wakeLock;
    private NotificationManager nm;
    private long lastNotifyMs;

    static void start(Context ctx) {
        start(ctx, null);
    }

    static void start(Context ctx, String modelId) {
        Intent i = new Intent(ctx, DownloadService.class).setAction(ACTION_START);
        if (modelId != null && !modelId.isEmpty()) i.putExtra(EXTRA_MODEL_ID, modelId);
        if (Build.VERSION.SDK_INT >= 26) ctx.startForegroundService(i); else ctx.startService(i);
    }

    static void pause(Context ctx) {
        try {
            ModelDownloader cur = ModelDownloader.currentInstance();
            if (cur != null) cur.pause();
            else ModelDownloader.get(ctx).pause();
        } catch (Exception ignored) {
        }
    }

    static void cancel(Context ctx) {
        try {
            ModelDownloader cur = ModelDownloader.currentInstance();
            if (cur != null) cur.cancel();
            else ModelDownloader.get(ctx).cancel();
        } catch (Exception ignored) {
        }
    }

    static String activeModelId() {
        return ModelDownloader.activeModelId();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onCreate() {
        super.onCreate();
        nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "Model download",
                    NotificationManager.IMPORTANCE_LOW);
            ch.setDescription("Progress of the one-time model download");
            nm.createNotificationChannel(ch);
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_PAUSE.equals(action)) {
            pause(this);
            return START_NOT_STICKY;
        }
        if (ACTION_CANCEL.equals(action)) {
            cancel(this);
            return START_NOT_STICKY;
        }
        String modelId = intent == null ? null : intent.getStringExtra(EXTRA_MODEL_ID);
        Notification n = build("Starting download…", 0, true);
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, n);
        }
        ModelDownloader dl;
        try {
            if (modelId != null && !modelId.isEmpty()) {
                ModelCatalog.ModelEntry entry = ModelCatalog.findById(ModelCatalog.loadEntries(this), modelId);
                if (entry == null) throw new java.io.IOException("Unknown model: " + modelId);
                activeModelLabel = entry.name;
                dl = ModelDownloader.forEntry(this, entry);
            } else {
                activeModelLabel = "";
                dl = ModelDownloader.get(this);
            }
        } catch (Exception e) {
            ModelDownloader.Listener l = ui;
            if (l != null) l.onError(e.getMessage() != null ? e.getMessage() : "Download could not start");
            finish("Download could not start: " + e.getMessage());
            return START_NOT_STICKY;
        }
        if (dl.isRunning()) return START_NOT_STICKY;
        acquireLocks();
        dl.start(new ModelDownloader.Listener() {
            @Override
            public void onProgress(long d, long tot, int idx, int cnt, String file, double mbps, String phase) {
                long now = System.currentTimeMillis();
                if (now - lastNotifyMs >= 1000) {
                    lastNotifyMs = now;
                    int pct = tot > 0 ? (int) ((d * 100L) / tot) : 0;
                    String spd = mbps > 0.05 ? String.format(Locale.US, " · %.1f MB/s", mbps) : "";
                    nm.notify(NOTIFICATION_ID, build(phase + " · " + pct + "%" + spd, pct, false));
                }
                ModelDownloader.Listener l = ui;
                if (l != null) l.onProgress(d, tot, idx, cnt, file, mbps, phase);
            }

            @Override
            public void onComplete() {
                ModelDownloader.Listener l = ui;
                if (l != null) l.onComplete();
                finish("Model ready. Runs fully offline from now on.");
            }

            @Override
            public void onPaused(long d, long tot) {
                ModelDownloader.Listener l = ui;
                if (l != null) l.onPaused(d, tot);
                finish(null);
            }

            @Override
            public void onError(String message) {
                ModelDownloader.Listener l = ui;
                if (l != null) l.onError(message);
                finish("Download stopped: " + message);
            }
        });
        return START_NOT_STICKY;
    }

    /** Android 15+ limits dataSync services to 6 hours a day; pause cleanly if we hit it. */
    @Override
    public void onTimeout(int startId, int fgsType) {
        pause(this);
    }

    @Override
    public void onDestroy() {
        releaseLocks();
        super.onDestroy();
    }

    private void finish(String finalText) {
        releaseLocks();
        if (Build.VERSION.SDK_INT >= 24) stopForeground(STOP_FOREGROUND_REMOVE); else stopForeground(true);
        if (finalText != null) nm.notify(NOTIFICATION_ID + 1, build(finalText, -1, false));
        stopSelf();
    }

    private Notification build(String text, int pct, boolean indeterminate) {
        Notification.Builder b = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        Intent open = new Intent(this, ChatActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        String title = (activeModelLabel != null && !activeModelLabel.isEmpty())
                ? activeModelLabel : (AppInfo.APP_NAME + " model");
        b.setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle(title)
                .setContentText(text)
                .setOnlyAlertOnce(true)
                .setContentIntent(PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE));
        if (pct >= 0) {
            b.setOngoing(true).setProgress(100, pct, indeterminate);
            Intent p = new Intent(this, DownloadService.class).setAction(ACTION_PAUSE);
            b.addAction(new Notification.Action.Builder(null, "Pause",
                    PendingIntent.getService(this, 1, p, PendingIntent.FLAG_IMMUTABLE)).build());
            Intent c = new Intent(this, DownloadService.class).setAction(ACTION_CANCEL);
            b.addAction(new Notification.Action.Builder(null, "Cancel",
                    PendingIntent.getService(this, 2, c, PendingIntent.FLAG_IMMUTABLE)).build());
        } else {
            b.setSmallIcon(android.R.drawable.stat_sys_download_done).setAutoCancel(true);
        }
        return b.build();
    }

    private void acquireLocks() {
        try {
            WifiManager wm = (WifiManager) getApplicationContext().getSystemService(Context.WIFI_SERVICE);
            if (wm != null && wifiLock == null) {
                // Keeps Wi-Fi from dozing on older Android; from Android 14 the foreground service
                // and the wake lock are what keep the download going with the screen off.
                @SuppressWarnings("deprecation")
                int mode = WifiManager.WIFI_MODE_FULL_HIGH_PERF;
                wifiLock = wm.createWifiLock(mode, "tf:model-download");
                wifiLock.setReferenceCounted(false);
                wifiLock.acquire();
            }
        } catch (Exception ignored) {
        }
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null && wakeLock == null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "tf:model-download");
            wakeLock.setReferenceCounted(false);
            wakeLock.acquire(8L * 60 * 60 * 1000); // released on finish; the timeout is only a backstop
        }
    }

    private void releaseLocks() {
        if (wifiLock != null && wifiLock.isHeld()) wifiLock.release();
        wifiLock = null;
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        wakeLock = null;
    }
}
