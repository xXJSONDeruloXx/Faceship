// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.content;

import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.nio.channels.FileChannel;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.function.BooleanSupplier;

/** Stages a user-selected extracted tree; never writes to the source or touches saves. */
public final class ContentStager {
    private static final Set<String> REQUIRED = new HashSet<>(java.util.Arrays.asList(
            "sys/main.dol", "sys/boot.bin", "sys/bi2.bin", "sys/fst.bin"));
    private static final int MAX_DEPTH = 32;
    private static final int MAX_ENTRIES = 65536;
    private static final long MAX_BYTES = 5L * 1024 * 1024 * 1024;

    public interface Node {
        String name();
        /** Stable provider identity, not a path. */
        String id();
        boolean directory();
        void children(Visitor visitor) throws IOException;
        InputStream open() throws IOException;
    }

    public interface Visitor {
        void visit(Node node) throws IOException;
    }

    /** Caller owns an app-private directory reserved for disposable game content, not saves. */
    public static Path stage(Path slots, Node source, Map<String, String> expected,
                             BooleanSupplier cancelled) throws IOException {
        return stage(slots, source, expected, cancelled, MAX_ENTRIES, MAX_BYTES);
    }

    static Path stage(Path slots, Node source, Map<String, String> expected,
                      BooleanSupplier cancelled, int maxEntries, long maxBytes) throws IOException {
        Map<String, String> hashes = new HashMap<>(expected);
        if (!hashes.keySet().equals(REQUIRED) ||
                hashes.values().stream().anyMatch(h -> h == null || !h.matches("[0-9a-f]{64}"))) {
            throw new IOException("A matching build identity is required.");
        }
        if (!source.directory()) throw new IOException("Select an extracted folder.");
        checkCancelled(cancelled);
        Files.createDirectories(slots);
        Path copy = Files.createDirectory(slots.resolve("slot-" + java.util.UUID.randomUUID()));
        Path marker = null;
        boolean published = false;
        try {
            Copy state = new Copy(cancelled, hashes, maxEntries, maxBytes);
            state.visit(source, copy, "", 0);
            if (!state.hashes.isEmpty() || !state.hasAssets) {
                throw new IOException("The extracted folder is missing required files.");
            }
            checkCancelled(cancelled);
            marker = Files.createTempFile(slots, "switch-", ".tmp");
            Files.write(marker, copy.getFileName().toString().getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            try (FileChannel f = FileChannel.open(marker, StandardOpenOption.WRITE)) { f.force(true); }
            checkCancelled(cancelled);
            Files.move(marker, slots.resolve("current"), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
            published = true;
            return copy;
        } finally {
            if (!published) {
                if (marker != null) Files.deleteIfExists(marker);
                Files.walkFileTree(copy, new SimpleFileVisitor<Path>() {
                    @Override public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) throws IOException {
                        Files.delete(file);
                        return FileVisitResult.CONTINUE;
                    }
                    @Override public FileVisitResult postVisitDirectory(Path dir, IOException error) throws IOException {
                        if (error != null) throw error;
                        Files.delete(dir);
                        return FileVisitResult.CONTINUE;
                    }
                });
            }
        }
    }

    public static Path current(Path slots) throws IOException {
        Path marker = slots.resolve("current");
        if (!Files.exists(marker, LinkOption.NOFOLLOW_LINKS)) return null;
        if (!Files.isRegularFile(marker, LinkOption.NOFOLLOW_LINKS) || Files.size(marker) > 64) {
            throw new IOException("Invalid content slot marker.");
        }
        String slot = new String(Files.readAllBytes(marker), java.nio.charset.StandardCharsets.US_ASCII);
        if (!slot.matches("slot-[0-9a-f-]{36}")) throw new IOException("Invalid content slot marker.");
        Path path = slots.resolve(slot);
        if (!Files.isDirectory(path, LinkOption.NOFOLLOW_LINKS)) throw new IOException("Content slot is missing.");
        return path;
    }

    /** Recheck the small boot/program identity after app updates before exposing a slot to runtime. */
    public static Path verifiedCurrent(Path slots, Map<String, String> expected) throws IOException {
        Path game = current(slots);
        if (game == null || !expected.keySet().equals(REQUIRED)) throw new IOException("No matching content.");
        long budget = 64L * 1024 * 1024;
        byte[] buffer = new byte[64 * 1024];
        for (String name : REQUIRED) {
            Path file = game.resolve(name);
            if (!Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS) || Files.size(file) == 0) {
                throw new IOException("Missing identity file.");
            }
            MessageDigest digest = sha256();
            try (InputStream in = Files.newInputStream(file)) {
                for (int n; (n = in.read(buffer)) != -1;) {
                    budget -= n;
                    if (budget < 0) throw new IOException("Identity files exceed the launch verification limit.");
                    digest.update(buffer, 0, n);
                }
            }
            if (!hex(digest.digest()).equals(expected.get(name))) throw new IOException("Content does not match.");
        }
        return game;
    }

    private static void checkCancelled(BooleanSupplier cancelled) throws InterruptedIOException {
        if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) {
            throw new InterruptedIOException("Content import was cancelled.");
        }
    }

    private static String safeName(String name) throws IOException {
        if (name == null || name.isEmpty() || name.equals(".") || name.equals("..") ||
                name.indexOf('/') >= 0 || name.indexOf('\\') >= 0 ||
                name.codePoints().anyMatch(Character::isISOControl) ||
                name.getBytes(java.nio.charset.StandardCharsets.UTF_8).length > 255) {
            throw new IOException("The provider returned an invalid file name.");
        }
        return name;
    }

    private static final class Copy {
        final BooleanSupplier cancelled;
        final Map<String, String> hashes;
        final Set<String> directories = new HashSet<>();
        final byte[] buffer = new byte[64 * 1024];
        long remaining;
        int entries;
        boolean hasAssets;

        Copy(BooleanSupplier cancelled, Map<String, String> hashes, int entries, long bytes) {
            this.cancelled = cancelled;
            this.hashes = hashes;
            this.entries = entries;
            this.remaining = bytes;
        }

        void visit(Node node, Path path, String relative, int depth) throws IOException {
            checkCancelled(cancelled);
            if (depth > MAX_DEPTH || --entries < 0) throw new IOException("Extracted folder is too complex.");
            if (node.directory()) {
                if (!directories.add(node.id())) throw new IOException("Repeated document directory.");
                if (depth != 0) Files.createDirectory(path);
                node.children(child -> {
                    // Ignore e.g. screenshots and save backups alongside the chosen extraction.
                    if (depth == 0 && !("sys".equals(child.name()) || "files".equals(child.name()))) return;
                    String name = safeName(child.name());
                    if (depth == 0 && !child.directory()) throw new IOException("Expected extracted subfolders.");
                    visit(child, path.resolve(name), depth == 0 ? name : relative + "/" + name, depth + 1);
                });
                return;
            }

            String expected = hashes.get(relative);
            MessageDigest stamp = expected == null ? null : sha256();
            long count = 0;
            try (InputStream in = node.open();
                 OutputStream out = Files.newOutputStream(path, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
                if (in == null) throw new IOException("The provider could not open an extracted file.");
                for (int n; (n = in.read(buffer)) != -1;) {
                    checkCancelled(cancelled);
                    if (n == 0) throw new IOException("The provider returned an incomplete file stream.");
                    if (n > remaining) throw new IOException("Extracted folder exceeds the import size limit.");
                    remaining -= n;
                    count += n;
                    out.write(buffer, 0, n);
                    if (stamp != null) stamp.update(buffer, 0, n);
                }
            }
            if (relative.startsWith("files/") && count > 0) hasAssets = true;
            if (expected != null) {
                if (count == 0 || !expected.equals(hex(stamp.digest()))) {
                    throw new IOException("Extracted program files do not match this build.");
                }
                hashes.remove(relative);
            }
        }
    }

    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new AssertionError(e); }
    }

    private static String hex(byte[] value) {
        StringBuilder out = new StringBuilder(2 * value.length);
        for (byte b : value) out.append(Character.forDigit((b & 255) >> 4, 16))
                .append(Character.forDigit(b & 15, 16));
        return out.toString();
    }

    private ContentStager() {}
}
