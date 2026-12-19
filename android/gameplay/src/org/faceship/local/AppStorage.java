// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.local;

import android.content.Context;
import org.faceship.content.ContentStager;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.FileAlreadyExistsException;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

final class AppStorage {
    static Path slots(Context context) {
        return context.getNoBackupFilesDir().toPath().resolve("content");
    }

    static Map<String, String> stamp(Context context) throws IOException {
        try (InputStream in = context.getAssets().open("local-content-stamp.json")) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] chunk = new byte[1024];
            for (int n; (n = in.read(chunk)) != -1;) {
                if (out.size() + n > 4096) throw new IOException("This APK has an invalid build stamp.");
                out.write(chunk, 0, n);
            }
            JSONObject document = new JSONObject(new String(out.toByteArray(), StandardCharsets.UTF_8));
            if (document.getInt("schema") != 1) throw new IOException("Unsupported build stamp.");
            JSONObject hashes = document.getJSONObject("sha256");
            Map<String, String> result = new HashMap<>();
            Iterator<String> keys = hashes.keys();
            while (keys.hasNext()) {
                String key = keys.next();
                result.put(key, hashes.getString(key));
            }
            return result;
        } catch (JSONException e) {
            throw new IOException("This APK has an invalid build stamp.", e);
        }
    }

    static String[] launchArgs(Context context) throws IOException {
        Path game = ContentStager.verifiedCurrent(slots(context), stamp(context));
        Path profile = context.getNoBackupFilesDir().toPath().resolve("profile");
        Path nand = profile.resolve("nand");
        Path settings = profile.resolve("settings.toml");
        Files.createDirectories(nand);
        try { Files.createFile(settings); } catch (FileAlreadyExistsException ignored) {}
        return new String[]{"--disc", game.toString(), "--nand", nand.toString(), "--settings", settings.toString()};
    }

    private AppStorage() {}
}
