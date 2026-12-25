"""

Tests for directory_listing.py.

"""

#%% Imports

import os

from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from megadetector.utils.directory_listing import create_html_index


#%% Support functions

class _LinkParser(HTMLParser):
    """
    Collects links, image sources, and text, the way a browser would read them.
    """

    def __init__(self):
        super().__init__()
        self.targets = []
        self.text = []

    def handle_starttag(self,tag,attrs): # noqa
        for name,value in attrs:
            if name in ('href','src'):
                self.targets.append(value)

    def handle_data(self,data): # noqa
        self.text.append(data)


#%% Tests

def test_links_to_names_with_special_characters(tmp_path):
    """
    Links and previews should work for file and folder names that contain characters with
    a special meaning in HTML or URLs.
    """

    folder_names = ["Jan's camera","Site #3","50% done","Caf\u00e9 \u65e5\u672c"]
    image_names = ["it's a fox & cub?.jpg" if os.name != 'nt' else "it's a fox & cub.jpg", "#1.jpg"]

    for folder_name in folder_names:
        (tmp_path / folder_name).mkdir()
        for image_name in image_names:
            (tmp_path / folder_name / image_name).write_bytes(b'')

    create_html_index(str(tmp_path))

    index_files = [tmp_path / 'index.html'] + [tmp_path / s / 'index.html' for s in folder_names]

    for index_file in index_files:
        parser = _LinkParser()
        parser.feed(index_file.read_text(encoding='utf-8'))
        assert len(parser.targets) >= 3
        for target in parser.targets:
            # The browser drops everything after "#" or "?"
            path = unquote(urlsplit(target).path)
            assert os.path.isfile(index_file.parent / path), target
        names = folder_names if index_file.parent == tmp_path else image_names
        for name in names:
            assert name in parser.text
