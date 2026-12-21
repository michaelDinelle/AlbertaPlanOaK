import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CACHE = Path('.oak-benchmarks/books')
EPUB = '{http://www.idpf.org/2007/ops}type'
NS = '{http://www.w3.org/1999/xhtml}'


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(path):
    with ZipFile(path) as z:
        root = z.namelist()[0] + 'src/epub/'
        opf = ET.fromstring(z.read(root + 'content.opf'))
        rights = opf.find('.//{*}rights').text
        require('United States public domain' in rights and 'CC0' in rights, path)
        people = [c.text for c in opf.iter() if c.get('id', '').startswith(('author', 'translator')) and
                  c.tag.endswith(('}creator', '}contributor'))]
        files = {i.get('id'): i.get('href') for i in opf.findall('.//{*}item')}
        paragraphs = []
        for i in opf.findall('.//{*}itemref'):
            body = ET.fromstring(z.read(root + files[i.get('idref')])).find(NS + 'body')
            if 'bodymatter' not in body.get(EPUB, '').split():
                continue
            for p in body.iter(NS + 'p'):
                text = ' '.join(''.join(p.itertext()).split())
                if text:
                    paragraphs.append(text)
        data = '\n'.join(paragraphs).encode()
        return data, dict(revision=z.comment.decode(), title=opf.find('.//{*}title').text,
                          writers=people, sha256=digest(data))


def fetch(work):
    rev = work['revision']
    repo = work['edition']
    require(re.fullmatch('[a-z0-9_-]+', repo) and re.fullmatch('[0-9a-f]{40}', rev), repo)
    archive = CACHE / 'raw' / (rev + '.zip')
    if not archive.exists():
        url = f'https://codeload.github.com/standardebooks/{repo}/zip/{rev}'
        partial = archive.with_suffix('.partial')
        subprocess.run(['curl', '-fLsS', '--retry', '3', '--max-time', '120', url, '-o', partial], check=True)
        partial.replace(archive)
    data, facts = extract(archive)
    require(work == dict(edition=repo, **facts), repo)
    return data


def check_overlap(works):
    anchors = {}
    normalized = [b' '.join(w.decode().casefold().encode().split()) for w in works]
    stride = 128
    duplicates = 0
    for i, data in enumerate(normalized):
        for at in range(0, len(data) - stride + 1, stride):
            anchors.setdefault(data[at:at+stride], []).append((i, at))
    for i, data in enumerate(normalized):
        for at in range(len(data) - stride + 1):
            for j, other in anchors.get(data[at:at+stride], ()):
                if i == j and at == other:
                    continue
                left = min(at, other, stride)
                while left and data[at-left:at] != normalized[j][other-left:other]:
                    left -= 1
                start = at - left
                pos = other - left
                if data[start:start+2*stride] == normalized[j][pos:pos+2*stride] and start+2*stride <= len(data):
                    require(i == j, f'overlap between works {i} and {j}')
                    require(start + 1024 > len(data) or data[start:start+1024] != data[pos:pos+1024],
                            f'repeated passage in work {i}')
                    duplicates += 1
    print(f'No cross-work matches of 256 normalized bytes. Within-work matching anchors of 256 bytes {duplicates}.')


def cut(data, counts):
    start = (len(data) - sum(counts)) // 2
    require(start >= 0, 'short work')
    start = data.index(b'\n', start) + 1
    for count in counts:
        while data[start] & 192 == 128:
            start += 1
        end = start + count - 1
        while data[end] & 192 == 128:
            end -= 1
        part = data[start:end] + b' ' * (start+count-1-end) + b'\n'
        part.decode()
        yield part
        start = end + 1


def streams(manifest):
    require(len(manifest['streams']) == 32, 'lane count')
    people, works, targets, support = set(), [], [], []

    def book(w):
        require(w['writers'] and not people.intersection(w['writers']), w)
        people.update(w['writers'])
        data = fetch(w)
        works.append(data)
        return data

    for w in manifest['development']:
        book(w)
    for lane in manifest['streams']:
        a = next(cut(book(lane['first']), [400000]))
        b = next(cut(book(lane['second']), [600000]))
        targets.append(a + b)
        support.extend(cut(book(lane['auxiliary']), [1000000]))
    check_overlap(works)
    require(len(set(targets + support)) == 64 and all(len(t) == 1000000 for t in targets + support), 'stream lengths')
    return b''.join(targets), b''.join(support)


def main():
    (CACHE / 'raw').mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / 'manifest.json').read_text())
    for role, data in zip(('targets', 'auxiliary'), streams(manifest)):
        sha = digest(data)
        require(sha == manifest[role], role)
        output = CACHE / sha
        if output.exists():
            require(output.read_bytes() == data, output)
        else:
            partial = output.with_suffix('.partial')
            partial.write_bytes(data)
            partial.replace(output)
        print(role, output, len(data))


if __name__ == '__main__':
    main()
