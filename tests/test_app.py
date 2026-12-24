"""ZeroDRAM.app: the page in the window of the app, and the files that the page reads itself. ZERODRAM_APP: the folder ZeroDRAM.app"""
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import zipfile

APP = os.environ.get('ZERODRAM_APP')
OFFICE = 'http://schemas.openxmlformats.org/'
LINKS = OFFICE + 'officeDocument/2006/relationships'


def pack(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items():
            z.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>' + text)
    return out.getvalue()


def links(*targets):
    inner = ''.join(f'<Relationship Id="rId{i + 1}" Type="x" Target="{t}"/>' for i, t in enumerate(targets))
    return f'<Relationships xmlns="{OFFICE}package/2006/relationships">{inner}</Relationships>'


def word():
    w = f'xmlns:w="{OFFICE}wordprocessingml/2006/main"'
    p = lambda text, style='': f'<w:p><w:pPr>{style}</w:pPr><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
    cell = lambda text: f'<w:tc><w:tcPr/>{p(text)}</w:tc>'
    return pack({'word/document.xml': f'''<w:document {w}><w:body>{p('Rent', '<w:pStyle w:val="Heading1"/>')}
        <w:p><w:r><w:t>Paid </w:t></w:r><w:r><w:t>monthly</w:t><w:tab/><w:t>640 €</w:t><w:br/><w:t>by bank</w:t></w:r></w:p>
        {p('keys', '<w:numPr><w:numId w:val="1"/></w:numPr>')}<w:p><w:del><w:r><w:delText>gone</w:delText></w:r></w:del><w:r><w:t>kept</w:t></w:r></w:p>
        <w:tbl><w:tr>{cell('Name')}{cell('Sum')}</w:tr><w:tr>{cell('Zoë &amp; Co')}{cell('1.920')}</w:tr></w:tbl></w:body></w:document>'''})


def excel():
    m = f'xmlns="{OFFICE}spreadsheetml/2006/main" xmlns:r="{LINKS}"'
    return pack({
        'xl/workbook.xml': f'<workbook {m}><sheets><sheet name="Costs 2026" sheetId="1" r:id="rId2"/><sheet name="Empty" sheetId="2" r:id="rId1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': links('worksheets/sheet2.xml', '/xl/worksheets/sheet1.xml'),
        'xl/sharedStrings.xml': f'<sst {m}><si><t>Day</t></si><si><r><t>Am</t></r><r><t>ount</t></r><rPh><t>x</t></rPh></si></sst>',
        'xl/styles.xml': f'<styleSheet {m}><numFmts><numFmt numFmtId="170" formatCode="[$-410]d\\ mmmm;@"/><numFmt numFmtId="171" formatCode="0.0&quot; days&quot;"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="170"/><xf numFmtId="171"/><xf numFmtId="22"/></cellXfs></styleSheet>',
        'xl/worksheets/sheet1.xml': f'''<worksheet {m}><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row>
            <row r="2"><c r="A2" s="1"><v>46380</v></c><c r="B2" s="2"><v>46381</v></c><c r="C2"><f>1+2</f><v>0.30000000000000004</v></c><c r="D2" s="3"><v>4.5</v></c></row>
            <row r="3"><c r="A3" s="4"><v>46380.75</v></c><c r="B3" t="inlineStr"><is><t>in line</t></is></c><c r="C3" t="b"><v>1</v></c><c r="AA3" t="str"><v>far</v></c></row></sheetData></worksheet>''',
        'xl/worksheets/sheet2.xml': f'<worksheet {m}><sheetData/></worksheet>',
    })


def slides():
    m = f'xmlns:p="{OFFICE}presentationml/2006/main" xmlns:a="{OFFICE}drawingml/2006/main" xmlns:r="{LINKS}"'
    slide = lambda *lines: f'<p:sld {m}><p:cSld><p:spTree><p:sp><p:txBody>' + ''.join(f'<a:p><a:r><a:t>{x}</a:t></a:r></a:p>' for x in lines) + '</p:txBody></p:sp></p:spTree></p:cSld></p:sld>'
    return pack({'ppt/presentation.xml': f'<p:presentation {m}><p:sldIdLst><p:sldId id="256" r:id="rId2"/><p:sldId id="257" r:id="rId1"/></p:sldIdLst></p:presentation>',
                'ppt/_rels/presentation.xml.rels': links('slides/slide1.xml', 'slides/slide2.xml'),
                'ppt/slides/slide1.xml': slide('Second', 'Ends here'), 'ppt/slides/slide2.xml': slide('First', 'Two lines')})


def open_document(kind, inner):
    names = ' '.join(f'xmlns:{x}="urn:oasis:names:tc:opendocument:xmlns:{y}:1.0"' for x, y in (('office', 'office'), ('text', 'text'), ('table', 'table'), ('draw', 'drawing')))
    return pack({'content.xml': f'<office:document-content {names}><office:body><office:{kind}>{inner}</office:{kind}></office:body></office:document-content>'})


FILES = [
    ('contract.docx', word(), 1, '# Rent\nPaid monthly\t640 €\nby bank\n- keys\nkept\nName | Sum\nZoë & Co | 1.920'),
    ('costs.xlsx', excel(), 2, '[sheet Costs 2026]\nDay\t\tAmount\n2026-12-24\t2026-12-25\t0.3\t4.5\n2026-12-24 18:00\tin line\tTRUE' + '\t' * 24 + 'far\n\n[sheet Empty]\n'),
    ('talk.pptx', slides(), 2, '[page 1]\nFirst\nTwo lines\n\n[page 2]\nSecond\nEnds here'),
    ('letter.odt', open_document('text', '<text:h text:outline-level="2">Dear  \n Zoë</text:h><text:p>two<text:s text:c="3"/>gaps<text:line-break/><text:span>and a line</text:span></text:p>'), 1,
     '## Dear Zoë\ntwo   gaps\nand a line'),
    ('table.ods', open_document('spreadsheet', '<table:table table:name="One"><table:table-row><table:table-cell><text:p>a</text:p></table:table-cell><table:table-cell table:number-columns-repeated="2"/>'
     '<table:table-cell><text:p>b</text:p></table:table-cell><table:table-cell table:number-columns-repeated="16000"/></table:table-row></table:table>'), 1, 'a |  |  | b'),
    ('talk.odp', open_document('presentation', '<draw:page><text:p>One</text:p></draw:page><draw:page><text:p>Two</text:p></draw:page>'), 2, '[page 1]\nOne\n\n[page 2]\nTwo'),
    ('note.txt', 'più caffè\n'.encode('utf-8'), None, 'più caffè'),
    ('old.csv', 'città;età\r\n'.encode('windows-1252'), None, 'città;età'),
    ('broken.docx', b'PK\x03\x04 nothing', None, None),
    ('hollow.docx', pack({'word/document.xml': f'<w:document xmlns:w="{OFFICE}wordprocessingml/2006/main"/>'}), None, None),
]
SCRIPT = '''const all = %s; take(all.map(([name, data]) => new File([Uint8Array.from(atob(data), c => c.charCodeAt(0))], name)));
while (files.some(f => !f.ready)) await new Promise(r => setTimeout(r, 20));
return JSON.stringify({files: files.map(f => ({name: f.name, text: f.text, pages: f.pages, error: f.error})), engine: engine.version, model: engine.model, cards: document.querySelectorAll('.card').length});'''


@unittest.skipUnless(APP and sys.platform == 'darwin', 'needs ZERODRAM_APP, on a Mac')
class App(unittest.TestCase):
    def test_page_and_files(self):
        with tempfile.TemporaryDirectory() as d:
            script = SCRIPT % json.dumps([(name, base64.b64encode(data).decode()) for name, data, *_ in FILES])
            r = subprocess.run([f'{APP}/Contents/MacOS/ZeroDRAM', '--picture', f'{d}/page.png', script], capture_output=True, text=True, timeout=90,
                               env={**os.environ, 'ZERODRAM_FOLDER': d + '/models'})
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            got = json.loads(r.stdout)
            self.assertGreater(pathlib.Path(d, 'page.png').stat().st_size, 20000)
        self.assertIsNone(got['model'])
        for (name, _, pages, text), f in zip(FILES, got['files']):
            with self.subTest(name):
                self.assertEqual(f['name'], name)
                if text is None:
                    self.assertTrue(f['error'])
                else:
                    self.assertEqual((f.get('error'), f.get('pages'), f['text'].strip()), (None, pages, text.strip()))
        left = subprocess.run(['pgrep', '-f', f'{APP}/Contents/Helpers/zerodram'], capture_output=True, text=True).stdout
        self.assertEqual(left, '')  # the engine has ended with the app


if __name__ == '__main__':
    unittest.main()
