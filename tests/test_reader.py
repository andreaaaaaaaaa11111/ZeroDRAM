"""Documents for models that read only text: PDF files, scans, pictures, office files, and files that are not what they say."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
import zipfile
from pathlib import Path

import test_server
from test_program import PROGRAM

MAC = sys.platform == 'darwin'
READER = Path(PROGRAM).with_name('zerodram-reader')
LINES = ['The bridge was opened in 1874', 'by the engineer Clara Benz.', 'It is 312 metres long.']


def pdf(pages, picture=None):
    """pages: lists of lines. picture: a JPEG file with its width and height, on every page instead."""
    objects = [b'<</Type/Catalog/Pages 2 0 R>>', None, b'<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>']
    if picture:
        data, w, h = picture
        objects.append(b'<</Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/DCTDecode/Length %d>>stream\n%b\nendstream' % (w, h, len(data), data))
    kids = []
    for lines in pages:
        text = b'q 595 0 0 842 0 0 cm /P Do Q' if picture else b'BT /F 24 Tf 60 740 Td 34 TL ' + b' '.join(b'(%b) Tj T*' % s.encode() for s in lines) + b' ET'
        objects.append(b'<</Length %d>>stream\n%b\nendstream' % (len(text), text))
        objects.append(b'<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Contents %d 0 R/Resources<</Font<</F 3 0 R>>%b>>>>' % (len(objects), b'/XObject<</P 4 0 R>>' if picture else b''))
        kids.append(b'%d 0 R' % len(objects))
    objects[1] = b'<</Type/Pages/Count %d/Kids[%b]>>' % (len(kids), b' '.join(kids))
    out, places = b'%PDF-1.4\n', []
    for i, o in enumerate(objects):
        places.append(len(out))
        out += b'%d 0 obj\n%b\nendobj\n' % (i + 1, o)
    table = b''.join(b'%010d 00000 n \n' % p for p in places)
    return out + b'xref\n0 %d\n0000000000 65535 f \n%btrailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % (len(objects) + 1, table, len(objects) + 1, len(out))


def docx(lines):
    body = ''.join(f'<w:p><w:r><w:t>{s}</w:t></w:r></w:p>' for s in lines)
    space = 'http://schemas.openxmlformats.org/'
    with tempfile.TemporaryFile() as f:
        with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('[Content_Types].xml', f'<Types xmlns="{space}package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                       '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
            z.writestr('_rels/.rels', f'<Relationships xmlns="{space}package/2006/relationships"><Relationship Id="r" Type="{space}officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
            z.writestr('word/document.xml', f'<w:document xmlns:w="{space}wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
        f.seek(0)
        return f.read()


@unittest.skipUnless(READER.exists() and (MAC or all(map(shutil.which, ('pdftotext', 'pdftoppm', 'tesseract')))), 'there is no reader')
class Reader(unittest.TestCase):
    call, json, get = (classmethod(getattr(test_server.Server, k).__func__) for k in ('call', 'json', 'get'))
    raw = test_server.Server.raw

    @classmethod
    def setUpClass(cls):
        cls.box = tempfile.TemporaryDirectory()
        cls.process, cls.port = cls.start()
        folder = Path(cls.box.name)
        (folder / 'x.pdf').write_bytes(pdf([LINES]))
        if MAC:
            subprocess.run(['sips', '-s', 'format', 'jpeg', '-z', '1684', '1190', 'x.pdf', '--out', 'x.jpg'], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        else:
            subprocess.run(['pdftoppm', '-jpeg', '-scale-to-x', '1190', '-scale-to-y', '1684', '-singlefile', 'x.pdf', 'x'], cwd=folder, check=True)
        cls.picture = (folder / 'x.jpg').read_bytes()

    @classmethod
    def start(cls, **env):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([PROGRAM, 'serve', cls.box.name, '--port', str(port)], env=dict(os.environ, **env), stderr=subprocess.PIPE)
        for _ in range(200):
            try:
                socket.create_connection(('127.0.0.1', port), 1).close()
                return p, port
            except OSError:
                time.sleep(.05)
        raise RuntimeError('no answer')

    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        cls.process.communicate(timeout=20)
        cls.box.cleanup()
        assert cls.process.returncode == 0

    def read(self, name, content):
        status, text = self.call(raw=content, path='/read', head={'X-Name': urllib.parse.quote(name)})
        self.assertEqual(status, 200, text)
        try:
            return [json.loads(line) for line in text.splitlines()]
        except ValueError:
            self.fail(text)

    def test_pdf(self):
        self.assertTrue(self.get('/engine')['reader'])
        pages = self.read('Übersicht (1).pdf', pdf([LINES, ['Second "page" \\\\ here, and it has enough words'], LINES]))
        self.assertEqual([(p['page'], p['pages'], p['seen']) for p in pages], [(1, 3, False), (2, 3, False), (3, 3, False)])
        for line in LINES:
            self.assertIn(line, pages[0]['text'])
        self.assertIn('Second "page" \\ here', pages[1]['text'])

    def assertSeen(self, page):
        """The words are right. A program that reads pictures may miss a space."""
        for line in LINES:
            self.assertIn(line.replace(' ', ''), page['text'].replace(' ', ''))

    def test_scan(self):
        pages = self.read('scan.pdf', pdf([[], []], (self.picture, 1190, 1684)))
        self.assertEqual([(p['page'], p['pages'], p['seen']) for p in pages], [(1, 2, True), (2, 2, True)])
        self.assertSeen(pages[1])

    def test_picture(self):
        page, = self.read('photo.JPG', self.picture)
        self.assertTrue(page['seen'])
        self.assertSeen(page)

    @unittest.skipUnless(MAC, 'only macOS brings a reader for office files along')
    def test_office(self):
        page, = self.read('letter.docx', docx(LINES))
        self.assertEqual(page['text'].split('\n')[:3], LINES)
        page, = self.read('letter.rtf', b'{\\rtf1 One\\par Two}')
        self.assertEqual(page['text'].split('\n')[:2], ['One', 'Two'])

    def test_wrong_files(self):
        for name, content in ('x.pdf', b'%PDF-1.4 nothing'), ('x.jpg', b'nothing'), ('x.docx', b'nothing'), ('x.pdf', b'\0' * 100), ('--help', b'x'), ('x.xyz', bytes(range(256))):
            self.assertIn('error', self.read(name, content)[-1], name)
        for cut in 700, 5000:
            self.read('x.jpg', self.picture[:cut])
        self.assertEqual(self.call(raw=b'x', path='/read')[0], 400)  # without a name
        self.assertEqual(self.call(method='GET', path='/read')[0], 405)
        self.assertIn(b'413', self.raw(b'POST /read HTTP/1.1\r\nHost: localhost\r\nX-Name: x.pdf\r\nContent-Length: 300000000\r\n\r\n'))

    def test_hang_up(self):
        content = pdf([[]] * 300, (self.picture, 1190, 1684))
        with socket.create_connection(('127.0.0.1', self.port), 5) as s:
            s.sendall(b'POST /read HTTP/1.1\r\nHost: localhost\r\nX-Name: x.pdf\r\nContent-Length: %d\r\n\r\n%b' % (len(content), content))
            self.assertIn(b'200 OK', s.recv(999))
        begin = time.time()
        self.assertEqual(len(self.read('x.pdf', pdf([LINES]))), 1)
        self.assertLess(time.time() - begin, 10)

    def test_key(self):
        p, port = self.start(ZERODRAM_KEY='secret')
        try:
            # Nobody has to send a large file to hear that the key is missing.
            with socket.create_connection(('127.0.0.1', port), 5) as s:
                s.sendall(b'POST /read HTTP/1.1\r\nHost: localhost\r\nX-Name: x.pdf\r\nContent-Length: 200000000\r\n\r\n')
                self.assertIn(b' 401 ', s.recv(999))
        finally:
            p.terminate()
            p.communicate(timeout=20)


if __name__ == '__main__':
    unittest.main()
