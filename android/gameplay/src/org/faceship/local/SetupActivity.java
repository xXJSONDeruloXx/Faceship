// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.local;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.CancellationSignal;
import android.os.OperationCanceledException;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import org.faceship.content.ContentStager;
import org.faceship.content.DocumentTree;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class SetupActivity extends Activity {
    private static final int PICK_FOLDER = 101;
    // One import at a time, also across Activity recreation while a provider closes a stream.
    private static final ExecutorService CONTENT_WORK = Executors.newSingleThreadExecutor();
    private TextView message;
    private Button pick, play, cancel;
    private CancellationSignal importSignal;
    private boolean starting;
    private boolean pickerOpen;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        pickerOpen = state != null && state.getBoolean("picking");
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        int pad = Math.round(24 * getResources().getDisplayMetrics().density);
        page.setPadding(pad, pad, pad, pad);
        message = new TextView(this);
        message.setText("Choose the extracted folder that matches this local build.");
        message.setTextSize(18);
        page.addView(message);
        pick = button(page, "Choose extracted folder", this::pickFolder);
        cancel = button(page, "Cancel import", () -> {
            if (importSignal != null) importSignal.cancel();
        });
        play = button(page, "Play", this::play);
        setContentView(page);
        refresh();
    }

    private Button button(LinearLayout page, String text, Runnable action) {
        Button button = new Button(this);
        button.setText(text);
        button.setOnClickListener(v -> action.run());
        page.addView(button);
        return button;
    }

    private void refresh() {
        boolean idle = importSignal == null && !starting && !pickerOpen;
        pick.setEnabled(idle);
        cancel.setEnabled(importSignal != null);
        try {
            play.setEnabled(idle && ContentStager.current(AppStorage.slots(this)) != null);
        } catch (IOException error) {
            play.setEnabled(false);
        }
    }

    private void pickFolder() {
        pickerOpen = true;
        refresh();
        try {
            startActivityForResult(DocumentTree.pick(), PICK_FOLDER);
        } catch (ActivityNotFoundException e) {
            pickerOpen = false;
            message.setText("Android Files isn’t available.");
            refresh();
        }
    }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK_FOLDER) return;
        pickerOpen = false;
        Uri selected = data == null ? null : data.getData();
        if (result != RESULT_OK || selected == null) {
            message.setText("No folder selected.");
            refresh();
            return;
        }
        CancellationSignal signal = new CancellationSignal();
        importSignal = signal;
        message.setText("Importing game files…");
        refresh();
        CONTENT_WORK.execute(() -> {
            String outcome;
            try {
                ContentStager.stage(AppStorage.slots(this),
                        DocumentTree.selected(getContentResolver(), selected, signal),
                        AppStorage.stamp(this), signal::isCanceled);
                outcome = "Game files are ready.";
            } catch (OperationCanceledException | InterruptedIOException cancelled) {
                outcome = "Import cancelled. Previous game files were kept.";
            } catch (IOException | SecurityException | IllegalArgumentException failed) {
                outcome = "Import failed. Select a complete extracted folder matching this build.";
            }
            String status = outcome;
            runOnUiThread(() -> {
                if (isDestroyed()) return;
                importSignal = null;
                message.setText(status);
                refresh();
            });
        });
    }

    private void play() {
        starting = true;
        refresh();
        CONTENT_WORK.execute(() -> {
            try {
                String[] args = AppStorage.launchArgs(this);
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    starting = false;
                    refresh();
                    startActivity(new Intent(this, GameActivity.class).putExtra(GameActivity.ARGS, args));
                });
            } catch (IOException error) {
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    starting = false;
                    message.setText("Game files don’t match this build. Import the matching folder.");
                    refresh();
                });
            }
        });
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        out.putBoolean("picking", pickerOpen);
        super.onSaveInstanceState(out);
    }

    @Override protected void onDestroy() {
        if (importSignal != null) importSignal.cancel();
        super.onDestroy();
    }
}
