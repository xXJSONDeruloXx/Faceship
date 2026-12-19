// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.content;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;

public final class ContentStagerTest {
    private static int id;
    private static final byte[] ONE = {(byte)'a'};
    private static final String HASH = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb";
    private static final Map<String, String> HASHES = new HashMap<>();
    static {
        for (String name : Arrays.asList("main.dol", "boot.bin", "bi2.bin", "fst.bin")) {
            HASHES.put("sys/" + name, HASH);
        }
    }
    private static final class Node implements ContentStager.Node {
        final String name;
        String identity = "id" + id++;
        final byte[] data;
        final Node[] children;
        Node(String name, byte[] data, Node... children) {
            this.name = name;
            this.data = data;
            this.children = children;
        }
        public String name() { return name; }
        public String id() { return identity; }
        public boolean directory() { return data == null; }
        public void children(ContentStager.Visitor visitor) throws IOException {
            for (Node item : children) visitor.visit(item);
        }
        public InputStream open() { return new ByteArrayInputStream(data); }
    }

    private static Node file(String name) { return new Node(name, ONE); }
    private static Node dir(String name, Node... children) { return new Node(name, null, children); }
    private static Node content(Node first, Node... assets) {
        return dir("root", dir("sys", first, file("boot.bin"), file("bi2.bin"), file("fst.bin")),
                dir("files", assets), file("not-game-content"));
    }

    private static void require(boolean condition) {
        if (!condition) throw new AssertionError("Unexpected fixture result.");
    }

    private interface Test { void run() throws IOException; }
    private static void fails(Class<? extends IOException> type, Test test) throws IOException {
        try { test.run(); } catch (IOException actual) {
            if (type.isInstance(actual)) return;
            throw actual;
        }
        throw new AssertionError("Expected import to fail.");
    }

    public static void main(String[] args) throws IOException {
        Path slots = Path.of(args[0]).resolve("slots");
        require(ContentStager.current(slots) == null);
        Node good = content(file("main.dol"), dir("nested", file("asset")));
        Path first = ContentStager.stage(slots, good, HASHES, () -> false);
        require(first.equals(ContentStager.current(slots)) && Files.size(first.resolve("files/nested/asset")) == 1);
        require(!Files.exists(first.resolve("not-game-content")));
        System.out.println("PASS valid tree, nested file, and publication");
        fails(IOException.class, () -> ContentStager.stage(slots,
                content(new Node("main.dol", new byte[]{9}), file("asset")), HASHES, () -> false));
        fails(IOException.class, () -> ContentStager.stage(slots, content(file("main.dol")), HASHES, () -> false));
        fails(IOException.class, () -> ContentStager.stage(slots, good, new HashMap<>(), () -> false));
        require(first.equals(ContentStager.current(slots)));
        System.out.println("PASS wrong build, missing files, and absent stamp preserve prior content");
        for (String name : Arrays.asList("..", "../escape", "a/b", "a\\b", "a\n")) {
            fails(IOException.class, () -> ContentStager.stage(slots,
                    content(file("main.dol"), file(name)), HASHES, () -> false));
        }
        Node repeated = dir("again");
        Node parent = dir("parent", repeated);
        repeated.identity = parent.id();
        fails(IOException.class, () -> ContentStager.stage(slots,
                content(file("main.dol"), parent), HASHES, () -> false));
        fails(IOException.class, () -> ContentStager.stage(slots,
                content(file("main.dol"), file("same"), file("same")), HASHES, () -> false));
        System.out.println("PASS unsafe names, repeated directory IDs, duplicate paths");
        fails(IOException.class, () -> ContentStager.stage(slots, good, HASHES, () -> false, 1, 100));
        fails(IOException.class, () -> ContentStager.stage(slots, good, HASHES, () -> false, 100, 3));
        AtomicInteger steps = new AtomicInteger();
        fails(InterruptedIOException.class, () -> ContentStager.stage(slots, good, HASHES,
                () -> steps.incrementAndGet() > 9));
        require(first.equals(ContentStager.current(slots)));
        try (Stream<Path> entries = Files.list(slots)) { require(entries.count() == 2); }
        System.out.println("PASS limits and mid-copy cancellation remove partial data");
        Path second = ContentStager.stage(slots, good, HASHES, () -> false);
        require(second.equals(ContentStager.current(slots)) && Files.isDirectory(first));
        require(!first.equals(second));
        require(second.equals(ContentStager.verifiedCurrent(slots, HASHES)));
        Map<String, String> newBuild = new HashMap<>(HASHES);
        newBuild.put("sys/boot.bin", HASH.replace('a', 'b'));
        fails(IOException.class, () -> ContentStager.verifiedCurrent(slots, newBuild));
        require(second.equals(ContentStager.current(slots)));
        Files.write(second.resolve("sys/fst.bin"), new byte[] {1, 2, 3});
        fails(IOException.class, () -> ContentStager.verifiedCurrent(slots, HASHES));
        System.out.println("PASS replacement preserves old slot; changed build and altered identity cannot launch");
    }
}
