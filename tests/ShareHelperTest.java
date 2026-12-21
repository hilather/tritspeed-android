package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * JVM tests for Item 3 (Share-to-app): URL extraction from Chrome/browser shares,
 * ACTION_PROCESS_TEXT quoting, multi-file & multi-screenshot prompt framing, and chip summaries.
 */
public final class ShareHelperTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        testSharedUrlExtraction();
        testQuoteSelection();
        testMultiDocumentAndMultiImageFraming();
        testChipSummaryAndWindowWarning();
        System.out.println("ShareHelperTest ok");
    }

    private static void testSharedUrlExtraction() {
        // Bare HTTPS URL
        ShareHelper.SharedLink bare = ShareHelper.extractSharedUrl(null, "https://en.wikipedia.org/wiki/Vulkan");
        check(bare != null && "https://en.wikipedia.org/wiki/Vulkan".equals(bare.url), "bare url");

        // Chrome share: subject + bare URL
        ShareHelper.SharedLink subj = ShareHelper.extractSharedUrl("Galaxy S26 Specs", "https://www.gsmarena.com/s26.php");
        check(subj != null && "Galaxy S26 Specs".equals(subj.title)
                && "https://www.gsmarena.com/s26.php".equals(subj.url), "subject + url");

        // Browser share: Title\nURL
        ShareHelper.SharedLink titleNewline = ShareHelper.extractSharedUrl(null, "Vulkan Guide\nhttps://docs.vulkan.org/spec/");
        check(titleNewline != null && "Vulkan Guide".equals(titleNewline.title)
                && "https://docs.vulkan.org/spec/".equals(titleNewline.url), "title + newline + url");

        // Browser share: Title - URL
        ShareHelper.SharedLink titleDash = ShareHelper.extractSharedUrl(null, "My Article - https://example.org/post?id=7");
        check(titleDash != null && "My Article".equals(titleDash.title)
                && "https://example.org/post?id=7".equals(titleDash.url), "title - url");

        // Reject unsafe/local/HTTP URLs
        check(ShareHelper.extractSharedUrl(null, "http://example.org/insecure") == null, "http rejected");
        check(ShareHelper.extractSharedUrl(null, "https://127.0.0.1/admin") == null, "loopback rejected");
        check(ShareHelper.extractSharedUrl(null, "https://192.168.1.1/") == null, "LAN rejected");
        check(ShareHelper.extractSharedUrl(null, "javascript:alert(1)") == null, "js rejected");

        // Reject multi-sentence prose or multiple URLs (including mixed http:// + https://)
        check(ShareHelper.extractSharedUrl(null, "Read this note. Then check https://example.org/a for details.") == null,
                "multi-sentence prose should stay text");
        check(ShareHelper.extractSharedUrl(null, "https://example.org/a https://example.org/b") == null,
                "multiple urls should stay text");
        check(ShareHelper.extractSharedUrl(null, "http://foo.local https://example.org/a") == null,
                "mixed http + https must stay text");

        // Balanced parentheses (Wikipedia URLs), uppercase HTTPS, and trailing punctuation
        ShareHelper.SharedLink wiki = ShareHelper.extractSharedUrl(null, "Vulkan - https://en.wikipedia.org/wiki/Vulkan_(API).");
        check(wiki != null && "https://en.wikipedia.org/wiki/Vulkan_(API)".equals(wiki.url),
                "balanced parens wiki url: " + (wiki == null ? "null" : wiki.url));
        ShareHelper.SharedLink upper = ShareHelper.extractSharedUrl(null, "HTTPS://EXAMPLE.ORG/News");
        check(upper != null && "https://example.org/News".equals(upper.url), "uppercase HTTPS normalized");
    }

    private static void testQuoteSelection() {
        String q = ShareHelper.quoteSelection("Line one\r\nLine two");
        check("> Line one\n> Line two\n\n".equals(q), "quoted selection: " + q);
        check("".equals(ShareHelper.quoteSelection("   ")), "blank selection empty");
    }

    private static void testMultiDocumentAndMultiImageFraming() throws Exception {
        DocumentAttachment.Extracted d1 = new DocumentAttachment.Extracted("a.txt", "text/plain", "Alpha body", 0, false, 0);
        DocumentAttachment.Extracted d2 = new DocumentAttachment.Extracted("b.pdf", "application/pdf", "--- page 1 ---\nBeta body", 1, false, 0);

        String twoDocs = ShareHelper.formatDocumentsForModel(Arrays.asList(d1, d2), "Compare them");
        check(twoDocs.contains("Attached file: a.txt") && twoDocs.contains("Attached file: b.pdf (1 page)")
                && twoDocs.endsWith("\n\nCompare them"), "multi-doc framing: " + twoDocs);

        ImageAttachment.Prepared img1 = new ImageAttachment.Prepared("shot1.png", "/tmp/1.rgb", "t1.jpg", 672, 1440, 945);
        ImageAttachment.Prepared img2 = new ImageAttachment.Prepared("shot2.png", "/tmp/2.rgb", "t2.jpg", 672, 1440, 945);
        JSONObject msg = ShareHelper.buildMultiAttachmentUserMessage(Arrays.asList(img1, img2), Collections.emptyList(), "Compare screenshots");
        JSONArray parts = msg.getJSONArray("content");
        check(parts.length() == 3, "2 images + 1 text part: " + parts.length());
        check("image".equals(parts.getJSONObject(0).getString("type")) && "/tmp/1.rgb".equals(parts.getJSONObject(0).getString("rgb_path")), "img 1");
        check("image".equals(parts.getJSONObject(1).getString("type")) && "/tmp/2.rgb".equals(parts.getJSONObject(1).getString("rgb_path")), "img 2");
        check("text".equals(parts.getJSONObject(2).getString("type")) && "Compare screenshots".equals(parts.getJSONObject(2).getString("text")), "text part");

        // Saved history sanitization counts multiple images cleanly
        JSONObject sanitized = ImageAttachment.sanitizeImageMessageForSavedHistory(msg);
        check("[2 images]\nCompare screenshots".equals(sanitized.getString("content")),
                "multi-image saved history marker: " + sanitized.getString("content"));

        // joinRawDocuments avoids double <file> tags when trimming multi-file batches
        String joined = ShareHelper.joinRawDocuments(Arrays.asList(d1, d2));
        check(!joined.contains("<file>") && joined.contains("=== a.txt ===") && joined.contains("=== b.pdf ==="),
                "joinRawDocuments plain headers: " + joined);
    }

    private static void testChipSummaryAndWindowWarning() {
        ImageAttachment.Prepared img1 = new ImageAttachment.Prepared("shot1.png", "/tmp/1.rgb", "t1.jpg", 672, 1440, 945);
        ImageAttachment.Prepared img2 = new ImageAttachment.Prepared("shot2.png", "/tmp/2.rgb", "t2.jpg", 672, 1440, 945);
        String twoImgs = ShareHelper.chipSummary(Collections.emptyList(), 0, Arrays.asList(img1, img2));
        check(twoImgs.contains("2 images") && twoImgs.contains("1,890 tokens"), "2 images chip: " + twoImgs);

        List<DocumentAttachment.Extracted> twoDocs = Arrays.asList(
                new DocumentAttachment.Extracted("one.pdf", "application/pdf", "x", 2, false, 0),
                new DocumentAttachment.Extracted("two.md", "text/markdown", "y", 0, false, 0));
        String docsChip = ShareHelper.chipSummary(twoDocs, 3200, Collections.emptyList());
        check(docsChip.contains("2 files") && docsChip.contains("3,200 tokens"), "2 files chip: " + docsChip);

        check(ShareHelper.needsWindowWarning(4000, 4096, false), "4000 + 512 > 4096 needs warning");
        check(!ShareHelper.needsWindowWarning(3000, 4096, false), "3000 + 512 <= 4096 fits");
    }
}
