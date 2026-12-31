package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Every chat, one small JSON file each in the app's private files folder (chats/ID.json): the history sent to the
 * engine, the bubbles as shown (role and text, in order), Canvas on or off, the last Canvas page, a title and the
 * times. current.txt names the open chat, so it comes back after Android kills the app in the background. New chat
 * only starts a new ID, so the old chat stays in the list. Files are written whole to a temp file and renamed over
 * the old one, so a kill during the write leaves the previous version, never half a file.
 */
final class ChatStore {
    private static final String DIR = "chats";
    private static final String CURRENT = "current.txt";
    /** The single file of the app before 12 Dec 2026; moved into chats/ once. */
    private static final String LEGACY = "chat.json";

    private ChatStore() {}

    /** One row of the chat list. */
    static final class Summary {
        final String id;
        final String title;
        final String preview;
        final long updated;
        final boolean hasAttachment;
        final boolean hasRememberedDoc;
        final boolean hasWebLookups;
        final boolean pinned;

        Summary(String id, String title, long updated) {
            this(id, title, "", updated, false, false, false, false);
        }

        Summary(String id, String title, String preview, long updated,
                boolean hasAttachment, boolean hasRememberedDoc, boolean hasWebLookups) {
            this(id, title, preview, updated, hasAttachment, hasRememberedDoc, hasWebLookups, false);
        }

        Summary(String id, String title, String preview, long updated,
                boolean hasAttachment, boolean hasRememberedDoc, boolean hasWebLookups, boolean pinned) {
            this.id = id;
            this.title = title == null ? "Chat" : title;
            this.preview = preview == null ? "" : preview;
            this.updated = updated;
            this.hasAttachment = hasAttachment;
            this.hasRememberedDoc = hasRememberedDoc;
            this.hasWebLookups = hasWebLookups;
            this.pinned = pinned;
        }
    }

    private static File chatsDir(File dir) {
        File d = new File(dir, DIR);
        if (!d.isDirectory() && !d.mkdirs()) android.util.Log.w("TensorFold", "Chats folder could not be made");
        return d;
    }

    private static boolean validId(String id) {
        return id != null && id.matches("[0-9]{1,19}");
    }

    static String newId() {
        return String.valueOf(System.currentTimeMillis());
    }

    /** The title shown in the list: the first question, on one line, at most 60 characters. */
    static String titleOf(JSONArray bubbles) {
        for (int i = 0; i < bubbles.length(); i++) {
            JSONObject b = bubbles.optJSONObject(i);
            if (b != null && "user".equals(b.optString("role"))) {
                String t = b.optString("text").replaceAll("\\s+", " ").trim();
                if (!t.isEmpty()) return t.length() > 60 ? t.substring(0, 59) + "…" : t;
                JSONObject att = b.optJSONObject("attachment");
                if (att != null) {
                    String fn = att.optString("name", "").trim();
                    if (!fn.isEmpty()) return fn.length() > 60 ? fn.substring(0, 59) + "…" : fn;
                }
                if (b.optJSONObject("image") != null) return "[image]";
            }
        }
        return "Chat";
    }

    /** Verified sources saved on an assistant bubble (empty if none). */
    static List<WebSecurity.Source> bubbleSources(JSONObject bubble) {
        if (bubble == null) return Collections.emptyList();
        return WebSecurity.TurnGuard.sourcesFromJson(bubble.optJSONArray("sources"));
    }

    /** Collapsible lookup steps saved on an assistant bubble (empty if none). */
    static List<AgentTools.Step> bubbleSteps(JSONObject bubble) {
        if (bubble == null) return Collections.emptyList();
        return AgentTools.Step.listFromJson(bubble.optJSONArray("steps"));
    }

    static void save(File dir, String id, JSONArray history, JSONArray bubbles, boolean canvas, String canvasHtml) {
        save(dir, id, history, bubbles, canvas, canvasHtml, null, 0);
    }

    static void save(File dir, String id, JSONArray history, JSONArray bubbles, boolean canvas, String canvasHtml, String reasoningEffort) {
        save(dir, id, history, bubbles, canvas, canvasHtml, reasoningEffort, 0);
    }

    static void save(File dir, String id, JSONArray history, JSONArray bubbles, boolean canvas, String canvasHtml, String reasoningEffort, int windowOverride) {
        if (!validId(id)) return;
        try {
            File f = new File(chatsDir(dir), id + ".json");
            long created = Long.parseLong(id);
            String title = titleOf(bubbles);
            boolean customTitle = false;
            boolean pinned = false;
            if (f.isFile()) {
                JSONObject prev = read(f);
                if (prev != null) {
                    if (prev.optBoolean("customTitle", false)) {
                        String prevTitle = ChatListFormat.normalizeOneLine(prev.optString("title", ""));
                        if (!prevTitle.isEmpty()) {
                            title = prevTitle;
                            customTitle = true;
                        }
                    }
                    pinned = prev.optBoolean("pinned", false);
                }
            }
            JSONObject o = new JSONObject()
                    .put("version", 2)
                    .put("id", id)
                    .put("title", title)
                    .put("created", created)
                    .put("updated", System.currentTimeMillis())
                    .put("history", history)
                    .put("bubbles", bubbles)
                    .put("canvas", canvas);
            if (customTitle) o.put("customTitle", true);
            if (pinned) o.put("pinned", true);
            if (canvasHtml != null) o.put("canvasHtml", canvasHtml);
            if (reasoningEffort != null) o.put("reasoningEffort", reasoningEffort);
            if (windowOverride > 0) o.put("windowOverride", windowOverride);
            writeWhole(f, o.toString());
            setCurrent(dir, id);
        } catch (IOException | JSONException | NumberFormatException e) {
            android.util.Log.w("TensorFold", "Chat could not be saved: " + e);
        }
    }

    /** Pins or unpins a saved chat atomically. Returns true if updated. */
    static boolean setPinned(File dir, String id, boolean pinned) {
        if (!validId(id)) return false;
        File f = new File(chatsDir(dir), id + ".json");
        JSONObject o = read(f);
        if (o == null) return false;
        try {
            if (pinned) o.put("pinned", true);
            else o.remove("pinned");
            writeWhole(f, o.toString());
            return true;
        } catch (IOException | JSONException e) {
            android.util.Log.w("TensorFold", "Chat pin state could not be saved: " + e);
            return false;
        }
    }

    /**
     * Renames a saved chat atomically; blank input clears any custom title and restores the default title.
     * Returns the resulting saved title, or {@code null} if the chat could not be renamed.
     */
    static String rename(File dir, String id, String newTitle) {
        if (!validId(id)) return null;
        File f = new File(chatsDir(dir), id + ".json");
        JSONObject o = read(f);
        if (o == null) return null;
        try {
            String clean = ChatListFormat.normalizeOneLine(newTitle);
            String finalTitle;
            if (clean.isEmpty()) {
                o.remove("customTitle");
                finalTitle = titleOf(o.optJSONArray("bubbles"));
            } else {
                finalTitle = ChatListFormat.ellipsize(clean, ChatListFormat.MAX_TITLE_CHARS);
                o.put("customTitle", true);
            }
            o.put("title", finalTitle);
            writeWhole(f, o.toString());
            return finalTitle;
        } catch (IOException | JSONException e) {
            android.util.Log.w("TensorFold", "Chat could not be renamed: " + e);
            return null;
        }
    }

    /** The chat with this ID, or null when there is none or it cannot be read. */
    static JSONObject load(File dir, String id) {
        if (!validId(id)) return null;
        return read(new File(chatsDir(dir), id + ".json"));
    }

    /** The open chat (moving the old single-file chat into the list first), or null. */
    static JSONObject loadCurrent(File dir) {
        migrateLegacy(dir);
        return load(dir, current(dir));
    }

    static String current(File dir) {
        File f = new File(dir, CURRENT);
        if (!f.isFile()) return null;
        try {
            String id = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8).trim();
            return validId(id) ? id : null;
        } catch (IOException e) {
            return null;
        }
    }

    /** Names the open chat; null means a new, still empty one. */
    static void setCurrent(File dir, String id) {
        File f = new File(dir, CURRENT);
        if (id == null) {
            f.delete();
            return;
        }
        try {
            writeWhole(f, id);
        } catch (IOException e) {
            android.util.Log.w("TensorFold", "Open chat could not be noted: " + e);
        }
    }

    /** All saved chats, newest first. A file that cannot be read is left alone and not listed. */
    static List<Summary> list(File dir) {
        migrateLegacy(dir);
        List<Summary> out = new ArrayList<>();
        File[] files = chatsDir(dir).listFiles((d, name) -> name.endsWith(".json"));
        if (files == null) return out;
        java.util.Set<String> rememberedIds = StateStore.savedChatIds(dir);
        for (File f : files) {
            String id = f.getName().substring(0, f.getName().length() - 5);
            if (!validId(id)) continue;
            JSONObject o = read(f);
            if (o == null) continue;
            JSONArray bs = o.optJSONArray("bubbles");
            if (bs == null || bs.length() == 0) continue;
            String title = ChatListFormat.resolveTitle(o.optString("title", ""), bs);
            String preview = ChatListFormat.previewOf(bs);
            long updated = o.optLong("updated", f.lastModified());
            boolean hasAttachment = ChatListFormat.hasAttachedDocument(bs);
            boolean hasRememberedDoc = rememberedIds.contains(id);
            boolean hasWebLookups = ChatListFormat.hasWebLookups(bs);
            boolean pinned = o.optBoolean("pinned", false);
            out.add(new Summary(id, title, preview, updated, hasAttachment, hasRememberedDoc, hasWebLookups, pinned));
        }
        Collections.sort(out, (a, b) -> {
            if (a.pinned != b.pinned) return a.pinned ? -1 : 1;
            return Long.compare(b.updated, a.updated);
        });
        return out;
    }

    static void delete(File dir, String id) {
        if (!validId(id)) return;
        File f = new File(chatsDir(dir), id + ".json");
        JSONObject saved = read(f);
        if (saved != null) {
            JSONArray bs = saved.optJSONArray("bubbles");
            if (bs != null) {
                for (int i = 0; i < bs.length(); i++) {
                    JSONObject b = bs.optJSONObject(i);
                    JSONObject img = b != null ? b.optJSONObject("image") : null;
                    if (img != null) {
                        String thumb = img.optString("thumb", "");
                        File tf = ImageAttachment.resolveThumbFile(dir, thumb);
                        if (tf != null && tf.isFile()) tf.delete();
                        JSONArray extraThumbs = img.optJSONArray("thumbs");
                        if (extraThumbs != null) {
                            for (int t = 0; t < extraThumbs.length(); t++) {
                                File ef = ImageAttachment.resolveThumbFile(dir, extraThumbs.optString(t, ""));
                                if (ef != null && ef.isFile()) ef.delete();
                            }
                        }
                    }
                }
            }
        }
        f.delete();
        StateStore.delete(dir, id);
        if (id.equals(current(dir))) setCurrent(dir, null);
    }

    private static JSONObject read(File f) {
        if (!f.isFile()) return null;
        try {
            JSONObject o = new JSONObject(new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8));
            if (o.optJSONArray("history") == null || o.optJSONArray("bubbles") == null) return null;
            return o;
        } catch (IOException | JSONException e) {
            android.util.Log.w("TensorFold", "Saved chat could not be read: " + f.getName() + " " + e);
            return null;
        }
    }

    private static void writeWhole(File f, String text) throws IOException {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (!tmp.renameTo(f)) {
            tmp.delete();
            throw new IOException("rename failed");
        }
    }

    /** The app before 12 Dec 2026 kept one chat in chat.json: it becomes the open chat in the list. */
    private static void migrateLegacy(File dir) {
        File old = new File(dir, LEGACY);
        if (!old.isFile()) return;
        JSONObject o = read(old);
        if (o == null || o.optJSONArray("bubbles").length() == 0) {
            if (o != null) old.delete();   // an empty old chat; an unreadable one is left where it is
            return;
        }
        String id = String.valueOf(old.lastModified() > 0 ? old.lastModified() : System.currentTimeMillis());
        File to = new File(chatsDir(dir), id + ".json");
        try {
            o.put("version", 2).put("id", id).put("title", titleOf(o.optJSONArray("bubbles")))
                    .put("created", Long.parseLong(id)).put("updated", Long.parseLong(id));
            writeWhole(to, o.toString());
            setCurrent(dir, id);
            old.delete();
        } catch (IOException | JSONException e) {
            android.util.Log.w("TensorFold", "Old chat could not be moved: " + e);
        }
    }
}
