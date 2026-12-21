package com.thinkoff.tensorfold;

import android.app.job.JobInfo;
import android.app.job.JobScheduler;
import android.content.ComponentName;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.net.Uri;
import android.provider.DocumentsContract;

import java.io.File;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * On-device Local Library SQLite FTS5 (BM25) index (Item 4).
 *
 * Stores persisted SAF folder URIs, file metadata (mtime + size for incremental re-indexing),
 * and ~400-token chunks in the app's private SQLite database ({@code library.db}), surviving app updates.
 * Automatically detects SQLite FTS5 support and falls back to {@link LibraryQuery#rankBm25} if unavailable.
 */
final class LibraryIndex {
    private LibraryIndex() {}

    static final String PREF_ENABLED = "library_search_enabled";
    private static final String DB_NAME = "library.db";
    private static final int DB_VERSION = 1;
    private static final int REINDEX_JOB_ID = 7349;
    private static final long REINDEX_PERIOD_MS = 6L * 60L * 60L * 1000L; // 6 hours while charging
    private static final int MAX_FILES_PER_FOLDER = 2000;
    private static final int MAX_TREE_DEPTH = 6;

    static final class FolderInfo {
        final String treeUri;
        final String name;
        final long addedAt;

        FolderInfo(String treeUri, String name, long addedAt) {
            this.treeUri = treeUri;
            this.name = name;
            this.addedAt = addedAt;
        }
    }

    static final class Stats {
        final int folderCount;
        final int fileCount;
        final int passageCount;
        final long dbBytes;

        Stats(int folderCount, int fileCount, int passageCount, long dbBytes) {
            this.folderCount = folderCount;
            this.fileCount = fileCount;
            this.passageCount = passageCount;
            this.dbBytes = dbBytes;
        }
    }

    static final class IndexProgress {
        final int scannedFiles;
        final int indexedFiles;
        final int skippedUnchanged;
        final int failedFiles;
        final int totalPassages;

        IndexProgress(int scannedFiles, int indexedFiles, int skippedUnchanged, int failedFiles, int totalPassages) {
            this.scannedFiles = scannedFiles;
            this.indexedFiles = indexedFiles;
            this.skippedUnchanged = skippedUnchanged;
            this.failedFiles = failedFiles;
            this.totalPassages = totalPassages;
        }
    }

    interface ProgressListener {
        void onProgress(String statusLine);
    }

    private static volatile DbHelper helper;
    private static volatile Boolean fts5Supported;
    private static volatile Boolean cachedHasPassages;
    private static final Object REINDEX_LOCK = new Object();
    private static final java.util.concurrent.atomic.AtomicBoolean REINDEXING = new java.util.concurrent.atomic.AtomicBoolean(false);
    private static volatile java.util.concurrent.atomic.AtomicBoolean activeReindexCancel;

    private static synchronized DbHelper db(Context c) {
        if (helper == null) {
            helper = new DbHelper(c.getApplicationContext());
            try {
                helper.setWriteAheadLoggingEnabled(true);
            } catch (Exception ignored) {}
        }
        return helper;
    }

    static boolean isReindexing() {
        return REINDEXING.get();
    }

    static boolean enabled(Context c) {
        return EngineSetup.prefs(c).getBoolean(AgentTools.PREF, true)
                && EngineSetup.prefs(c).getBoolean(PREF_ENABLED, true);
    }

    static boolean enabledPref(Context c) {
        return EngineSetup.prefs(c).getBoolean(PREF_ENABLED, true);
    }

    static void setEnabledPref(Context c, boolean on) {
        EngineSetup.prefs(c).edit().putBoolean(PREF_ENABLED, on).apply();
    }

    /** Refreshes the in-memory passage presence cache off the UI thread. */
    static boolean refreshPassagesCache(Context c) {
        boolean has = false;
        try {
            SQLiteDatabase r = db(c).getReadableDatabase();
            try (Cursor cur = r.rawQuery("SELECT 1 FROM chunks LIMIT 1", null)) {
                has = cur.moveToFirst();
            }
        } catch (Exception e) {
            has = false;
        }
        cachedHasPassages = has;
        return has;
    }

    /** Non-blocking on the UI thread: returns cached passage presence (warmed on startup and every mutation). */
    static boolean hasPassages(Context c) {
        Boolean cached = cachedHasPassages;
        if (cached != null) return cached;
        if (android.os.Looper.getMainLooper() == android.os.Looper.myLooper()) {
            return false;
        }
        return refreshPassagesCache(c);
    }

    static boolean isReadyForModel(Context c) {
        return enabled(c) && hasPassages(c);
    }

    /** Ensures the periodic charging job is scheduled and warms the in-memory passages cache off the UI thread. */
    static void ensureScheduledIfNeeded(Context c) {
        refreshPassagesCache(c);
        if (!listFolders(c).isEmpty()) {
            scheduleChargingJob(c);
        }
    }

    static void addFolder(Context c, Uri treeUri, String displayName) {
        if (treeUri == null) return;
        String uriStr = treeUri.toString();
        String name = (displayName == null || displayName.trim().isEmpty()) ? uriStr : displayName.trim();
        SQLiteDatabase w = db(c).getWritableDatabase();
        ContentValues cv = new ContentValues();
        cv.put("uri", uriStr);
        cv.put("name", name);
        cv.put("added_at", System.currentTimeMillis());
        w.insertWithOnConflict("folders", null, cv, SQLiteDatabase.CONFLICT_REPLACE);
        scheduleChargingJob(c);
    }

    static void removeFolder(Context c, String treeUri) {
        if (treeUri == null || treeUri.isEmpty()) return;
        // Cancel any running reindex and acquire REINDEX_LOCK so a background scan cannot re-insert rows for this folder.
        java.util.concurrent.atomic.AtomicBoolean runningCancel = activeReindexCancel;
        if (runningCancel != null) runningCancel.set(true);
        synchronized (REINDEX_LOCK) {
            SQLiteDatabase w = db(c).getWritableDatabase();
            w.beginTransaction();
            try {
                try (Cursor cur = w.rawQuery("SELECT uri FROM files WHERE folder_uri = ?", new String[]{treeUri})) {
                    while (cur.moveToNext()) {
                        deleteFileRows(w, cur.getString(0));
                    }
                }
                w.delete("folders", "uri = ?", new String[]{treeUri});
                w.setTransactionSuccessful();
            } finally {
                w.endTransaction();
            }
            cachedHasPassages = scalarInt(w, "SELECT COUNT(*) FROM chunks") > 0;
        }
        try {
            c.getApplicationContext().getContentResolver().releasePersistableUriPermission(
                    Uri.parse(treeUri), android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (Exception ignored) {}
        if (listFolders(c).isEmpty()) {
            cancelChargingJob(c);
        }
    }

    static List<FolderInfo> listFolders(Context c) {
        List<FolderInfo> out = new ArrayList<>();
        try {
            SQLiteDatabase r = db(c).getReadableDatabase();
            try (Cursor cur = r.rawQuery("SELECT uri, name, added_at FROM folders ORDER BY added_at ASC", null)) {
                while (cur.moveToNext()) {
                    out.add(new FolderInfo(cur.getString(0), cur.getString(1), cur.getLong(2)));
                }
            }
        } catch (Exception ignored) {}
        return out;
    }

    static Stats stats(Context c) {
        int folders = 0, files = 0, passages = 0;
        long bytes = 0L;
        try {
            SQLiteDatabase r = db(c).getReadableDatabase();
            folders = scalarInt(r, "SELECT COUNT(*) FROM folders");
            files = scalarInt(r, "SELECT COUNT(*) FROM files");
            passages = scalarInt(r, "SELECT COUNT(*) FROM chunks");
            File f = c.getApplicationContext().getDatabasePath(DB_NAME);
            if (f != null) {
                if (f.isFile()) bytes += f.length();
                File wal = new File(f.getPath() + "-wal");
                if (wal.isFile()) bytes += wal.length();
                File shm = new File(f.getPath() + "-shm");
                if (shm.isFile()) bytes += shm.length();
            }
        } catch (Exception ignored) {}
        return new Stats(folders, files, passages, bytes);
    }

    /** Schedules periodic charging-only background re-indexing via Android's built-in JobScheduler. */
    static void scheduleChargingJob(Context c) {
        try {
            JobScheduler js = (JobScheduler) c.getApplicationContext().getSystemService(Context.JOB_SCHEDULER_SERVICE);
            if (js == null) return;
            JobInfo job = new JobInfo.Builder(REINDEX_JOB_ID,
                    new ComponentName(c.getApplicationContext(), LibraryIndexJobService.class))
                    .setRequiresCharging(true)
                    .setPeriodic(REINDEX_PERIOD_MS)
                    .build();
            js.schedule(job);
        } catch (Exception ignored) {}
    }

    static void cancelChargingJob(Context c) {
        try {
            JobScheduler js = (JobScheduler) c.getApplicationContext().getSystemService(Context.JOB_SCHEDULER_SERVICE);
            if (js != null) js.cancel(REINDEX_JOB_ID);
        } catch (Exception ignored) {}
    }

    /**
     * Incrementally scans all configured folders, skipping files whose (mtime, size) haven't changed,
     * pruning deleted files ONLY when the folder walk completed without errors or truncation,
     * and extracting/chunking new or modified PDFs, Markdown, and text files.
     * Must be called off the UI thread.
     */
    static IndexProgress reindexIncremental(Context c, ProgressListener progress,
                                            java.util.concurrent.atomic.AtomicBoolean cancelled) {
        return reindexIncremental(c, progress, cancelled, false);
    }

    static IndexProgress reindexIncremental(Context c, ProgressListener progress,
                                            java.util.concurrent.atomic.AtomicBoolean cancelled,
                                            boolean yieldToGeneration) {
        java.util.concurrent.atomic.AtomicBoolean internalCancel = new java.util.concurrent.atomic.AtomicBoolean(false);
        synchronized (REINDEX_LOCK) {
            activeReindexCancel = internalCancel;
            REINDEXING.set(true);
            try {
                return reindexIncrementalLocked(c.getApplicationContext(), progress, cancelled, internalCancel, yieldToGeneration);
            } finally {
                REINDEXING.set(false);
                if (activeReindexCancel == internalCancel) {
                    activeReindexCancel = null;
                }
            }
        }
    }

    private static boolean shouldStopReindex(java.util.concurrent.atomic.AtomicBoolean callerCancelled,
                                             java.util.concurrent.atomic.AtomicBoolean internalCancel,
                                             boolean yieldToGeneration) {
        return (callerCancelled != null && callerCancelled.get())
                || (internalCancel != null && internalCancel.get())
                || (yieldToGeneration && EngineBridge.isBusy());
    }

    private static IndexProgress reindexIncrementalLocked(Context c, ProgressListener progress,
                                                          java.util.concurrent.atomic.AtomicBoolean callerCancelled,
                                                          java.util.concurrent.atomic.AtomicBoolean internalCancel,
                                                          boolean yieldToGeneration) {
        List<FolderInfo> folders = listFolders(c);
        SQLiteDatabase w = db(c).getWritableDatabase();

        int scanned = 0, indexed = 0, skipped = 0, failed = 0;

        for (FolderInfo folder : folders) {
            if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) break;
            Uri treeUri = Uri.parse(folder.treeUri);
            Map<String, long[]> existing = loadExistingFiles(w, folder.treeUri);
            Set<String> seenUris = new HashSet<>();

            List<ScannedDoc> docs = new ArrayList<>();
            boolean[] walkComplete = {true};
            java.util.concurrent.atomic.AtomicBoolean walkCancel = new java.util.concurrent.atomic.AtomicBoolean(false);
            try {
                String rootDocId = DocumentsContract.getTreeDocumentId(treeUri);
                walkTree(c, treeUri, rootDocId, 0, docs, callerCancelled, internalCancel, yieldToGeneration, walkComplete);
            } catch (Exception e) {
                android.util.Log.w("tritspeed", "Library walk failed for " + folder.name + ": " + e);
                continue;
            }

            for (ScannedDoc doc : docs) {
                if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) break;
                scanned++;
                String uriStr = doc.docUri.toString();
                seenUris.add(uriStr);

                long[] prev = existing.get(uriStr);
                boolean hasMetadata = (doc.mtime > 0L || doc.size > 0L);
                if (hasMetadata && prev != null && prev[0] == doc.mtime && prev[1] == doc.size) {
                    skipped++;
                    continue;
                }

                if (progress != null) {
                    progress.onProgress("Indexing " + doc.name + " (" + scanned + "/" + docs.size() + ")…");
                }
                try {
                    if (doc.size > DocumentAttachment.MAX_FILE_BYTES) {
                        failed++;
                        continue;
                    }
                    byte[] raw;
                    try (InputStream in = c.getContentResolver().openInputStream(doc.docUri)) {
                        raw = DocumentAttachment.readBounded(in, DocumentAttachment.MAX_FILE_BYTES);
                    }
                    if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) break;
                    long effectiveSize = doc.size > 0L ? doc.size : raw.length;
                    boolean isPdf = DocumentAttachment.isPdfMimeOrName(doc.name, doc.mime);
                    DocumentAttachment.Extracted ext = isPdf
                            ? PdfTextExtractor.extractFromBytes(c, raw, doc.name)
                            : DocumentAttachment.extractTextBytes(raw, doc.name, doc.mime);
                    List<LibraryChunker.Chunk> chunks = LibraryChunker.chunkDocument(
                            uriStr, doc.name, ext.text, ext.isPdf());
                    if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) break;
                    upsertFileAndChunks(w, folder.treeUri, uriStr, doc.name, doc.mime,
                            effectiveSize, doc.mtime, ext.pageCount, chunks);
                    indexed++;
                } catch (Exception e) {
                    failed++;
                }
            }

            // Prune files removed from this folder ONLY if the tree walk completed with zero errors/caps and wasn't cancelled.
            if (walkComplete[0] && !shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) {
                w.beginTransaction();
                try {
                    for (String oldUri : existing.keySet()) {
                        if (!seenUris.contains(oldUri)) {
                            deleteFileRows(w, oldUri);
                        }
                    }
                    w.setTransactionSuccessful();
                } finally {
                    w.endTransaction();
                }
            }
        }

        int totalPassages = scalarInt(w, "SELECT COUNT(*) FROM chunks");
        cachedHasPassages = totalPassages > 0;
        return new IndexProgress(scanned, indexed, skipped, failed, totalPassages);
    }

    /** Searches the local library using SQLite FTS5 BM25 (or pure-Java BM25 fallback). */
    static List<LibraryQuery.PassageHit> search(Context c, String rawQuery, int limit) {
        int cap = Math.max(1, Math.min(20, limit));
        String ftsQuery = LibraryQuery.buildFts5Query(rawQuery);
        if (ftsQuery.isEmpty()) return Collections.emptyList();

        SQLiteDatabase r = db(c).getReadableDatabase();
        if (hasFts5(r)) {
            List<LibraryQuery.PassageHit> hits = new ArrayList<>();
            // SQLite FTS5 bm25() returns more negative values for better matches -> ORDER BY score ASC.
            String sql = "SELECT c.file_uri, c.file_name, c.page, c.heading, c.body, "
                    + "bm25(chunks_fts, 1.0, 2.0, 1.5) AS rank "
                    + "FROM chunks_fts JOIN chunks c ON chunks_fts.rowid = c.id "
                    + "WHERE chunks_fts MATCH ? "
                    + "ORDER BY rank ASC LIMIT ?";
            try (Cursor cur = r.rawQuery(sql, new String[]{ftsQuery, String.valueOf(cap)})) {
                while (cur.moveToNext()) {
                    hits.add(new LibraryQuery.PassageHit(
                            cur.getString(0), cur.getString(1), cur.getInt(2),
                            cur.getString(3), cur.getString(4), -cur.getDouble(5)));
                }
                return hits;
            } catch (Exception e) {
                android.util.Log.w("tritspeed", "FTS5 query failed, falling back to Java BM25: " + e);
            }
        }

        // Pure-Java BM25 fallback when FTS5 isn't compiled into the platform SQLite.
        List<LibraryChunker.Chunk> all = new ArrayList<>();
        try (Cursor cur = r.rawQuery("SELECT file_uri, file_name, page, heading, body, tokens FROM chunks LIMIT 20000", null)) {
            while (cur.moveToNext()) {
                all.add(new LibraryChunker.Chunk(cur.getString(0), cur.getString(1),
                        cur.getInt(2), cur.getString(3), cur.getString(4), cur.getInt(5)));
            }
        } catch (Exception ignored) {}
        return LibraryQuery.rankBm25(rawQuery, all, cap);
    }

    /** Executes the {@code search_library} agent tool off the UI thread. */
    static AgentTools.Result runSearchTool(Context c, String query, WebSecurity.TurnGuard guard) {
        if (!enabled(c)) return AgentTools.Result.refused("library search is turned off in Settings");
        String q = query == null ? "" : query.trim();
        if (q.isEmpty()) return AgentTools.Result.refused("the library search query is empty");
        List<LibraryQuery.PassageHit> hits = search(c, q, LibraryQuery.DEFAULT_TOP_PASSAGES);
        return LibraryQuery.formatPassagesForModel(q, hits, WebTools.maxFetchChars(c), guard);
    }

    // ---------- Internal SQLite & SAF tree helpers ----------

    private static final class ScannedDoc {
        final Uri docUri;
        final String name;
        final String mime;
        final long size;
        final long mtime;

        ScannedDoc(Uri docUri, String name, String mime, long size, long mtime) {
            this.docUri = docUri;
            this.name = name;
            this.mime = mime;
            this.size = size;
            this.mtime = mtime;
        }
    }

    private static void walkTree(Context c, Uri treeUri, String parentDocId, int depth,
                                 List<ScannedDoc> out,
                                 java.util.concurrent.atomic.AtomicBoolean callerCancelled,
                                 java.util.concurrent.atomic.AtomicBoolean internalCancel,
                                 boolean yieldToGeneration,
                                 boolean[] walkComplete) {
        if (depth > MAX_TREE_DEPTH) {
            walkComplete[0] = false;
            return;
        }
        if (out.size() >= MAX_FILES_PER_FOLDER) {
            walkComplete[0] = false;
            return;
        }
        if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) {
            walkComplete[0] = false;
            return;
        }
        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId);
        String[] cols = {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE,
                DocumentsContract.Document.COLUMN_SIZE,
                DocumentsContract.Document.COLUMN_LAST_MODIFIED
        };
        try (Cursor cur = c.getContentResolver().query(childrenUri, cols, null, null, null)) {
            if (cur == null) {
                walkComplete[0] = false;
                return;
            }
            while (cur.moveToNext()) {
                if (shouldStopReindex(callerCancelled, internalCancel, yieldToGeneration)) {
                    walkComplete[0] = false;
                    return;
                }
                if (out.size() >= MAX_FILES_PER_FOLDER) {
                    walkComplete[0] = false;
                    return;
                }
                String docId = cur.getString(0);
                String name = cur.getString(1);
                String mime = cur.getString(2);
                long size = cur.isNull(3) ? 0L : cur.getLong(3);
                long mtime = cur.isNull(4) ? 0L : cur.getLong(4);
                if (docId == null || name == null) continue;
                if (name.startsWith(".")) continue; // skip hidden files/folders
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    walkTree(c, treeUri, docId, depth + 1, out, callerCancelled, internalCancel, yieldToGeneration, walkComplete);
                } else if (LibraryChunker.isSupportedLibraryFile(name, mime)) {
                    Uri docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId);
                    out.add(new ScannedDoc(docUri, name, mime == null ? "" : mime, size, mtime));
                }
            }
        } catch (Exception e) {
            walkComplete[0] = false;
            android.util.Log.w("tritspeed", "Could not read folder children: " + e);
        }
    }

    private static Map<String, long[]> loadExistingFiles(SQLiteDatabase db, String folderUri) {
        Map<String, long[]> out = new HashMap<>();
        try (Cursor cur = db.rawQuery("SELECT uri, mtime, size FROM files WHERE folder_uri = ?", new String[]{folderUri})) {
            while (cur.moveToNext()) {
                out.put(cur.getString(0), new long[]{cur.getLong(1), cur.getLong(2)});
            }
        }
        return out;
    }

    private static void upsertFileAndChunks(SQLiteDatabase w, String folderUri, String fileUri,
                                            String name, String mime, long size, long mtime, int pages,
                                            List<LibraryChunker.Chunk> chunks) {
        w.beginTransaction();
        try {
            deleteFileRows(w, fileUri);
            ContentValues fv = new ContentValues();
            fv.put("uri", fileUri);
            fv.put("folder_uri", folderUri);
            fv.put("name", name);
            fv.put("mime", mime);
            fv.put("size", size);
            fv.put("mtime", mtime);
            fv.put("indexed_at", System.currentTimeMillis());
            fv.put("page_count", pages);
            w.insertWithOnConflict("files", null, fv, SQLiteDatabase.CONFLICT_REPLACE);

            for (LibraryChunker.Chunk ch : chunks) {
                ContentValues cv = new ContentValues();
                cv.put("file_uri", ch.fileUri);
                cv.put("file_name", ch.fileName);
                cv.put("page", ch.page);
                cv.put("heading", ch.heading);
                cv.put("body", ch.body);
                cv.put("tokens", ch.tokens);
                // SQLite AFTER INSERT/DELETE triggers keep chunks_fts atomically in sync with chunks.
                w.insertOrThrow("chunks", null, cv);
            }
            w.setTransactionSuccessful();
        } finally {
            w.endTransaction();
        }
    }

    private static void deleteFileRows(SQLiteDatabase w, String fileUri) {
        // SQLite AFTER DELETE trigger keeps chunks_fts atomically in sync with chunks.
        w.delete("chunks", "file_uri = ?", new String[]{fileUri});
        w.delete("files", "uri = ?", new String[]{fileUri});
    }

    private static boolean hasFts5(SQLiteDatabase db) {
        Boolean cached = fts5Supported;
        if (cached != null) return cached;
        boolean ok = false;
        try (Cursor cur = db.rawQuery("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks_fts'", null)) {
            ok = cur.moveToFirst();
        } catch (Exception ignored) {}
        fts5Supported = ok;
        return ok;
    }

    private static int scalarInt(SQLiteDatabase db, String sql) {
        try (Cursor cur = db.rawQuery(sql, null)) {
            return cur.moveToFirst() ? cur.getInt(0) : 0;
        }
    }

    private static final class DbHelper extends SQLiteOpenHelper {
        DbHelper(Context ctx) {
            super(ctx, DB_NAME, null, DB_VERSION);
        }

        @Override
        public void onCreate(SQLiteDatabase db) {
            db.execSQL("CREATE TABLE IF NOT EXISTS folders ("
                    + "uri TEXT PRIMARY KEY, name TEXT NOT NULL, added_at INTEGER NOT NULL)");
            db.execSQL("CREATE TABLE IF NOT EXISTS files ("
                    + "uri TEXT PRIMARY KEY, folder_uri TEXT NOT NULL, name TEXT NOT NULL, "
                    + "mime TEXT NOT NULL, size INTEGER NOT NULL, mtime INTEGER NOT NULL, "
                    + "indexed_at INTEGER NOT NULL, page_count INTEGER NOT NULL)");
            db.execSQL("CREATE INDEX IF NOT EXISTS idx_files_folder ON files(folder_uri)");
            db.execSQL("CREATE TABLE IF NOT EXISTS chunks ("
                    + "id INTEGER PRIMARY KEY AUTOINCREMENT, file_uri TEXT NOT NULL, file_name TEXT NOT NULL, "
                    + "page INTEGER NOT NULL, heading TEXT NOT NULL, body TEXT NOT NULL, tokens INTEGER NOT NULL)");
            db.execSQL("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_uri)");
            boolean createdFts = false;
            try {
                db.execSQL("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
                        + "body, heading, file_name, content='chunks', content_rowid='id', "
                        + "tokenize='unicode61 remove_diacritics 2')");
                createdFts = true;
            } catch (Exception e) {
                // Android 9/10 (SQLite 3.22) lacks remove_diacritics 2; retry with standard unicode61.
                try {
                    db.execSQL("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
                            + "body, heading, file_name, content='chunks', content_rowid='id', "
                            + "tokenize='unicode61')");
                    createdFts = true;
                } catch (Exception e2) {
                    android.util.Log.w("tritspeed", "SQLite FTS5 unavailable; will use BM25 fallback: " + e2);
                }
            }
            if (createdFts) {
                db.execSQL("CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN "
                        + "INSERT INTO chunks_fts(rowid, body, heading, file_name) "
                        + "VALUES (new.id, new.body, new.heading, new.file_name); END;");
                db.execSQL("CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN "
                        + "INSERT INTO chunks_fts(chunks_fts, rowid, body, heading, file_name) "
                        + "VALUES ('delete', old.id, old.body, old.heading, old.file_name); END;");
                db.execSQL("CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN "
                        + "INSERT INTO chunks_fts(chunks_fts, rowid, body, heading, file_name) "
                        + "VALUES ('delete', old.id, old.body, old.heading, old.file_name); "
                        + "INSERT INTO chunks_fts(rowid, body, heading, file_name) "
                        + "VALUES (new.id, new.body, new.heading, new.file_name); END;");
            }
            fts5Supported = createdFts;
        }

        @Override
        public void onUpgrade(SQLiteDatabase db, int oldVersion, int newVersion) {
            // Preserve existing indexed data across app updates.
        }
    }
}
