// SPDX-License-Identifier: GPL-3.0-or-later
package org.faceship.content;

import android.content.ContentResolver;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.CancellationSignal;
import android.provider.DocumentsContract;
import android.provider.DocumentsContract.Document;
import java.io.IOException;
import java.io.InputStream;

/** Adapter for a tree URI from the system picker. No broad storage permission. */
public final class DocumentTree implements ContentStager.Node {
    private static final String[] COLUMNS = {
        Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE
    };

    public static Intent pick() {
        return new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
    }

    public static DocumentTree selected(ContentResolver resolver, Uri chosen, CancellationSignal signal) throws IOException {
        if (chosen == null || !"content".equals(chosen.getScheme()) || !DocumentsContract.isTreeUri(chosen)) {
            throw new IOException("Select an extracted folder in Android Files.");
        }
        return new DocumentTree(resolver, chosen, DocumentsContract.getTreeDocumentId(chosen), "", true, signal);
    }

    private final ContentResolver resolver;
    private final Uri tree;
    private final String id;
    private final String name;
    private final boolean directory;
    private final CancellationSignal signal;

    private DocumentTree(ContentResolver resolver, Uri tree, String id, String name, boolean directory,
                         CancellationSignal signal) {
        this.resolver = resolver;
        this.tree = tree;
        this.id = id;
        this.name = name;
        this.directory = directory;
        this.signal = signal;
    }

    @Override public String name() { return name; }
    @Override public String id() { return id; }
    @Override public boolean directory() { return directory; }

    @Override public void children(ContentStager.Visitor visitor) throws IOException {
        Uri uri = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id);
        try (Cursor rows = resolver.query(uri, COLUMNS, null, null, null, signal)) {
            if (rows == null) throw new IOException("The provider could not read the selected folder.");
            for (int count = 0; rows.moveToNext(); count++) {
                if (count >= 65536) throw new IOException("The provider returned too many documents.");
                String childId = rows.getString(0);
                if (childId == null || childId.isEmpty()) throw new IOException("The provider omitted a document ID.");
                visitor.visit(new DocumentTree(resolver, tree, childId, rows.getString(1),
                        Document.MIME_TYPE_DIR.equals(rows.getString(2)), signal));
            }
        }
    }

    @Override public InputStream open() throws IOException {
        signal.throwIfCanceled();
        return resolver.openInputStream(DocumentsContract.buildDocumentUriUsingTree(tree, id));
    }
}
