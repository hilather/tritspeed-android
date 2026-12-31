package com.thinkoff.tensorfold;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Checks the installed model against the manifest bundled with this build (no network). First every file's presence
 * and size, which takes under a second and finds an unfinished or older download; then, if those all match, each
 * file's SHA-256, one file at a time and in 1 MB pieces, so it can be stopped between pieces. Each file gets its own
 * result, so a damaged one is named and only that one needs downloading again.
 */
final class ModelCheck {
    private ModelCheck() {}

    enum State { OK, MISSING, WRONG_SIZE, DAMAGED, NOT_CHECKED }

    static final class FileResult {
        final String path;
        final State state;
        final long expectedSize, actualSize;

        FileResult(String path, State state, long expectedSize, long actualSize) {
            this.path = path;
            this.state = state;
            this.expectedSize = expectedSize;
            this.actualSize = actualSize;
        }
    }

    static final class Report {
        final List<FileResult> files;
        /** True when every file was hashed: only then can the model be called intact. */
        final boolean hashed;
        final boolean stopped;
        final int verified;

        Report(List<FileResult> files, boolean hashed, boolean stopped, int verified) {
            this.files = files;
            this.hashed = hashed;
            this.stopped = stopped;
            this.verified = verified;
        }

        int count(State s) {
            int n = 0;
            for (FileResult f : files) if (f.state == s) n++;
            return n;
        }

        boolean intact() {
            return hashed && !stopped && count(State.OK) == files.size();
        }

        /** Files to delete so the download fetches them again (damaged or of the wrong size). */
        List<String> toFetchAgain() {
            List<String> out = new ArrayList<>();
            for (FileResult f : files) if (f.state == State.DAMAGED || f.state == State.WRONG_SIZE) out.add(f.path);
            return out;
        }

        String summary() {
            StringBuilder sb = new StringBuilder();
            int n = files.size();
            if (count(State.MISSING) + count(State.WRONG_SIZE) > 0) {
                sb.append("The model is incomplete or from another version: ")
                        .append(count(State.OK) + count(State.NOT_CHECKED)).append(" of ").append(n)
                        .append(" files have the size this build expects.\n");
            } else if (stopped) {
                int bad = count(State.DAMAGED);
                sb.append("Stopped: ").append(verified).append(" of ").append(n).append(" files verified, ")
                        .append(bad == 0 ? "none damaged so far.\n" : bad + " damaged.\n");
            } else if (intact()) {
                sb.append("All ").append(n).append(" model files are intact (SHA-256 checked).\n");
            } else {
                sb.append(count(State.DAMAGED)).append(" of ").append(n).append(" files are damaged.\n");
            }
            for (FileResult f : files) {
                switch (f.state) {
                    case MISSING: sb.append("\nMissing: ").append(f.path); break;
                    case WRONG_SIZE:
                        sb.append("\nWrong size: ").append(f.path).append(" (")
                                .append(ModelDownloader.formatBytes(f.actualSize)).append(", expected ")
                                .append(ModelDownloader.formatBytes(f.expectedSize)).append(")");
                        break;
                    case DAMAGED: sb.append("\nDamaged: ").append(f.path); break;
                    default: break;
                }
            }
            return sb.toString();
        }
    }

    interface Progress {
        /** doneBytes of totalBytes hashed; file is the one being hashed (index from 1). */
        void update(long doneBytes, long totalBytes, int fileIndex, int fileCount, String file);
    }

    /** Presence and size of every file; no reading. */
    static Report sizes(File dir, List<ModelDownloader.ManifestFile> manifest) {
        List<FileResult> out = new ArrayList<>();
        for (ModelDownloader.ManifestFile m : manifest) {
            File f = new File(dir, m.path);
            if (!f.isFile()) out.add(new FileResult(m.path, State.MISSING, m.size, 0));
            else if (f.length() != m.size) out.add(new FileResult(m.path, State.WRONG_SIZE, m.size, f.length()));
            else out.add(new FileResult(m.path, State.NOT_CHECKED, m.size, m.size));
        }
        return new Report(out, false, false, 0);
    }

    /** Sizes first; when all match, every file's SHA-256. stop ends it between 1 MB pieces. */
    static Report run(File dir, List<ModelDownloader.ManifestFile> manifest, AtomicBoolean stop, Progress progress)
            throws Exception {
        Report pre = sizes(dir, manifest);
        if (pre.count(State.MISSING) + pre.count(State.WRONG_SIZE) > 0) return pre;
        long total = 0;
        for (ModelDownloader.ManifestFile m : manifest) total += m.size;
        List<FileResult> out = new ArrayList<>();
        long done = 0;
        byte[] buf = new byte[1024 * 1024];
        int verified = 0;
        for (int i = 0; i < manifest.size(); i++) {
            ModelDownloader.ManifestFile m = manifest.get(i);
            if (stop.get()) {
                for (int j = i; j < manifest.size(); j++) {
                    out.add(new FileResult(manifest.get(j).path, State.NOT_CHECKED, manifest.get(j).size, manifest.get(j).size));
                }
                return new Report(out, false, true, verified);
            }
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            boolean cut = false;
            try (InputStream in = new FileInputStream(new File(dir, m.path))) {
                int n;
                while ((n = in.read(buf)) != -1) {
                    md.update(buf, 0, n);
                    done += n;
                    progress.update(done, total, i + 1, manifest.size(), m.path);
                    if (stop.get()) {
                        cut = true;
                        break;
                    }
                }
            }
            if (cut) {
                for (int j = i; j < manifest.size(); j++) {
                    out.add(new FileResult(manifest.get(j).path, State.NOT_CHECKED, manifest.get(j).size, manifest.get(j).size));
                }
                return new Report(out, false, true, verified);
            }
            String hex = hex(md.digest());
            out.add(new FileResult(m.path, hex.equals(m.sha256.toLowerCase(Locale.ROOT)) ? State.OK : State.DAMAGED, m.size, m.size));
            verified++;
        }
        return new Report(out, true, false, verified);
    }

    static final class LocalFileCheck {
        final String path;
        final boolean present;
        final long sizeBytes;
        final boolean headerOk;
        final String headerNote;
        final String sha256;

        LocalFileCheck(String path, boolean present, long sizeBytes,
                       boolean headerOk, String headerNote, String sha256) {
            this.path = path;
            this.present = present;
            this.sizeBytes = sizeBytes;
            this.headerOk = headerOk;
            this.headerNote = headerNote == null ? "" : headerNote;
            this.sha256 = sha256 == null ? "" : sha256;
        }
    }

    static final class LocalPackReport {
        final String modelName;
        final List<LocalFileCheck> files;
        final boolean stopped;
        final int hashedCount;

        LocalPackReport(String modelName, List<LocalFileCheck> files, boolean stopped, int hashedCount) {
            this.modelName = modelName == null ? "" : modelName;
            this.files = files;
            this.stopped = stopped;
            this.hashedCount = hashedCount;
        }

        int headerFailures() {
            int n = 0;
            for (LocalFileCheck f : files) if (f.present && !f.headerOk) n++;
            return n;
        }

        String summary() {
            StringBuilder sb = new StringBuilder();
            sb.append(modelName.isEmpty() ? "Model files" : modelName).append(" verification");
            if (stopped) sb.append(" (stopped early: ").append(hashedCount).append(" hashed)");
            sb.append("\n");
            int bad = headerFailures();
            if (bad > 0) {
                sb.append(bad).append(" file(s) failed header/shape validation.\n");
            }
            for (LocalFileCheck f : files) {
                sb.append("\n").append(f.path).append(": ");
                if (!f.present) {
                    sb.append("not found");
                    continue;
                }
                sb.append(ModelDownloader.formatBytes(f.sizeBytes));
                if (!f.headerNote.isEmpty()) {
                    sb.append(f.headerOk ? " · " : " · REFUSED: ").append(f.headerNote);
                }
                if (!f.sha256.isEmpty()) {
                    sb.append("\n  sha256: ").append(f.sha256);
                }
            }
            return sb.toString();
        }
    }

    /**
     * On-demand full verification for a locally installed model (built-in card without a remote
     * manifest): runs fast {@link PackVerifier} header checks and computes SHA-256 hashes in 1 MB
     * chunks so it can be stopped cleanly between chunks. Never called automatically on app open.
     */
    static LocalPackReport verifyAndHashModelFiles(File dir, ModelCatalog.ModelEntry entry,
                                                   AtomicBoolean stop, Progress progress) throws Exception {
        Set<String> names = new LinkedHashSet<>();
        names.add("config.json");
        names.add("tokenizer.json");
        if (entry != null) {
            if (entry.packFile != null && !entry.packFile.isEmpty()) names.add(entry.packFile);
            if (entry.bodyFile != null && !entry.bodyFile.isEmpty()) names.add(entry.bodyFile);
            if (entry.loraFile != null && !entry.loraFile.isEmpty()) names.add(entry.loraFile);
            if (entry.routerFile != null && !entry.routerFile.isEmpty()) names.add(entry.routerFile);
            if (entry.hereticEdit) {
                String hf = (entry.hereticFile != null && !entry.hereticFile.isEmpty())
                        ? entry.hereticFile : EngineSetup.HERETIC_EXPERTS_PACK_NAME;
                if (dir != null && !new File(dir, hf).isFile()
                        && EngineSetup.HERETIC_EXPERTS_PACK_NAME.equals(hf)
                        && new File(dir, EngineSetup.HERETIC_EXPERTS_ALT_NAME).isFile()) {
                    hf = EngineSetup.HERETIC_EXPERTS_ALT_NAME;
                }
                names.add(hf);
            }
        }
        List<String> list = new ArrayList<>(names);
        long totalBytes = 0L;
        for (String rel : list) {
            File f = dir != null ? new File(dir, rel) : null;
            if (f != null && f.isFile() && f.canRead()) totalBytes += f.length();
        }

        PackVerifier.ModelGeometry geom = PackVerifier.ModelGeometry.fromModelDir(dir);
        List<LocalFileCheck> results = new ArrayList<>(list.size());
        byte[] buf = new byte[1024 * 1024];
        long done = 0L;
        int hashed = 0;
        boolean stopped = false;

        for (int i = 0; i < list.size(); i++) {
            String rel = list.get(i);
            File f = dir != null ? new File(dir, rel) : null;
            if (f == null || !f.isFile()) {
                results.add(new LocalFileCheck(rel, false, 0L, true, "", ""));
                continue;
            }
            if (!f.canRead()) {
                results.add(new LocalFileCheck(rel, true, f.length(), false, "unreadable", ""));
                continue;
            }
            PackVerifier.Result hdr = verifyHeaderForEntryFile(f, rel, entry, geom);
            boolean hdrOk = hdr == null || hdr.ok;
            String hdrNote = hdr == null ? "" : (hdr.ok ? hdr.summary : hdr.error);
            if (stop != null && stop.get()) {
                stopped = true;
                results.add(new LocalFileCheck(rel, true, f.length(), hdrOk, hdrNote, ""));
                continue;
            }
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            boolean cut = false;
            try (InputStream in = new FileInputStream(f)) {
                int n;
                while ((n = in.read(buf)) != -1) {
                    md.update(buf, 0, n);
                    done += n;
                    if (progress != null) progress.update(done, totalBytes, i + 1, list.size(), rel);
                    if (stop != null && stop.get()) {
                        cut = true;
                        break;
                    }
                }
            }
            if (cut) {
                stopped = true;
                results.add(new LocalFileCheck(rel, true, f.length(), hdrOk, hdrNote, ""));
            } else {
                String digest = hex(md.digest());
                results.add(new LocalFileCheck(rel, true, f.length(), hdrOk, hdrNote, digest));
                hashed++;
            }
        }
        return new LocalPackReport(entry != null ? entry.name : "", results, stopped, hashed);
    }

    private static PackVerifier.Result verifyHeaderForEntryFile(File f, String rel,
                                                                ModelCatalog.ModelEntry entry,
                                                                PackVerifier.ModelGeometry geom) {
        if (entry == null) return null;
        if (rel.equals(entry.packFile)) return PackVerifier.verifyExpertPackHeader(f);
        if (rel.equals(entry.bodyFile)) return PackVerifier.verifyTernaryBody(f);
        if (rel.equals(entry.loraFile)) return PackVerifier.verifyLora(f, geom);
        if (rel.equals(entry.routerFile)) return PackVerifier.verifyRouterOverride(f, geom);
        if (rel.endsWith(".tshe")) return PackVerifier.verifyHereticEdit(f);
        return null;
    }

    static String hex(byte[] d) {
        StringBuilder sb = new StringBuilder(d.length * 2);
        for (byte b : d) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }
}
