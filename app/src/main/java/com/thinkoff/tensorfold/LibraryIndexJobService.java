package com.thinkoff.tensorfold;

import android.app.job.JobParameters;
import android.app.job.JobService;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Charging-only background incremental re-indexer for Local Library folders (Item 4).
 * Uses Android's native JobScheduler (zero extra dependencies; scheduled with setRequiresCharging(true)).
 */
public final class LibraryIndexJobService extends JobService {
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private volatile AtomicBoolean activeCancel;

    @Override
    public boolean onStartJob(final JobParameters params) {
        if (EngineBridge.isBusy()) {
            jobFinished(params, true); // defer while a reply is generating
            return false;
        }
        final AtomicBoolean jobCancelled = new AtomicBoolean(false);
        activeCancel = jobCancelled;
        executor.execute(() -> {
            boolean yieldedForGen = false;
            try {
                if (EngineBridge.isBusy()) {
                    yieldedForGen = true;
                } else {
                    LibraryIndex.reindexIncremental(getApplicationContext(), null, jobCancelled, true);
                    yieldedForGen = EngineBridge.isBusy();
                }
            } catch (Exception e) {
                android.util.Log.w("tritspeed", "Background library re-index failed: " + e);
            } finally {
                if (!jobCancelled.get()) {
                    jobFinished(params, yieldedForGen);
                }
            }
        });
        return true;
    }

    @Override
    public boolean onStopJob(JobParameters params) {
        AtomicBoolean c = activeCancel;
        if (c != null) c.set(true);
        return true; // reschedule when charging resumes
    }

    @Override
    public void onDestroy() {
        AtomicBoolean c = activeCancel;
        if (c != null) c.set(true);
        executor.shutdownNow();
        super.onDestroy();
    }
}
