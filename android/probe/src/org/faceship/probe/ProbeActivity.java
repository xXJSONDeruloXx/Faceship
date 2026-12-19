// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.probe;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.LinearLayout;
import android.widget.TextView;

public final class ProbeActivity extends Activity implements SurfaceHolder.Callback {
    static { System.loadLibrary("faceship_probe"); }

    private TextView result;
    private static native String inspectSurface(Surface surface);

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        result = new TextView(this);
        result.setText("Waiting for the Android surface…");
        content.addView(result);
        SurfaceView window = new SurfaceView(this);
        content.addView(window, new LinearLayout.LayoutParams(-1, 0, 1));
        window.getHolder().addCallback(this);
        setContentView(content);
    }

    @Override public void surfaceCreated(SurfaceHolder holder) {}
    @Override public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        String report = inspectSurface(holder.getSurface());
        Log.i("FaceShipProbe", report);
        result.setText("Stock Vulkan driver\n" + report);
    }
    @Override public void surfaceDestroyed(SurfaceHolder holder) {}
}
