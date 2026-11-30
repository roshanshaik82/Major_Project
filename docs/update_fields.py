"""Refresh TOC / list-of-figures fields in a .docx with LibreOffice, then save .docx and export .pdf.

Run with the system python that has the LibreOffice 'uno' module:
    /usr/bin/python3 docs/update_fields.py docs/output/project_report.docx
"""
import subprocess
import sys
import time
from pathlib import Path

import uno
from com.sun.star.beans import PropertyValue


def prop(name, value):
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


def main(path):
    path = Path(path).resolve()
    port = 2002
    office = subprocess.Popen(["soffice", "--headless", "--invisible", "--norestore",
                               f"--accept=socket,host=127.0.0.1,port={port};urp;"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ctx = None
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
        for _ in range(60):
            try:
                ctx = resolver.resolve(f"uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext")
                break
            except Exception:
                time.sleep(0.5)
        desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        doc = desktop.loadComponentFromURL(path.as_uri(), "_blank", 0, (prop("Hidden", True),))
        for _ in range(2):                       # twice: page numbers settle after the TOC grows
            idx = doc.getDocumentIndexes()
            for i in range(idx.getCount()):
                idx.getByIndex(i).update()
            doc.refresh()
        doc.storeToURL(path.as_uri(), (prop("FilterName", "MS Word 2007 XML"),))
        doc.storeToURL(path.with_suffix(".pdf").as_uri(), (prop("FilterName", "writer_pdf_Export"),))
        doc.close(True)
        print("updated", path, "and", path.with_suffix(".pdf"))
    finally:
        office.terminate()


if __name__ == "__main__":
    main(sys.argv[1])
