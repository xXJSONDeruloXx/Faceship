// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.local;

import org.libsdl.app.SDLActivity;

/** Non-exported activity; only the setup screen supplies verified local paths. */
public final class GameActivity extends SDLActivity {
    static final String ARGS = "org.faceship.local.LAUNCH_ARGS";

    @Override protected String[] getArguments() {
        String[] args = getIntent().getStringArrayExtra(ARGS);
        return args == null ? new String[0] : args;
    }

    @Override protected String[] getLibraries() {
        return new String[]{"SDL3", "main"};
    }
}
