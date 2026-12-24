#!/bin/sh
# zerodram-reader for Linux: the text of a document or a picture, with the programs pdftotext and pdftoppm (package
# poppler-utils) and tesseract. See reader.mm for what goes in and out.
file=$(mktemp) && dir=$(mktemp -d) || exit 1
trap 'rm -rf "$file" "$dir"' EXIT
trap 'exit 1' HUP INT TERM # without this it would go on, without its files
cat >"$file"
cd / || exit 1

refuse() {
    printf '{"error": "%s"}\n' "$1"
    exit 1
}
need() { command -v "$1" >/dev/null 2>&1 || refuse "the program $1 is not installed (package $2)"; }
# PAGE PAGES SEEN < TEXT. Characters that JSON does not allow are left out.
say() {
    printf '{"page": %s, "pages": %s, "seen": %s, "text": "' "$1" "$2" "$3"
    tr -d '\000-\010\013-\037\177' | sed 's/\\/\\\\/g; s/"/\\"/g; s/	/\\t/g' | awk '{printf "%s\\n", $0}'
    printf '"}\n'
}
# The languages that are installed, without the one that only finds the direction.
look() {
    need tesseract tesseract-ocr
    tesseract "$1" - -l "$(tesseract --list-langs 2>/dev/null | sed 1d | grep -v osd | head -n 8 | paste -s -d + -)" 2>/dev/null
}

case $(head -c 4 "$file") in
%PDF)
    need pdfinfo poppler-utils
    pages=$(pdfinfo "$file" 2>/dev/null | sed -n 's/^Pages: *//p')
    [ -n "$pages" ] || refuse 'this PDF is damaged or asks for a password'
    i=1
    while [ "$i" -le "$pages" ]; do
        pdftotext -f "$i" -l "$i" -layout "$file" "$dir/text" 2>/dev/null
        seen=false
        if [ "$(tr -cd '[:alnum:]' <"$dir/text" | wc -c)" -lt 24 ]; then # a scan
            pdftoppm -f "$i" -l "$i" -r 200 -png -singlefile "$file" "$dir/page" 2>/dev/null
            look "$dir/page.png" >"$dir/text"
            seen=true
        fi
        say "$i" "$pages" $seen <"$dir/text"
        i=$((i + 1))
    done
    ;;
*)
    case $1 in
    *.png | *.jpg | *.jpeg | *.tif | *.tiff | *.webp | *.bmp | *.gif | *.PNG | *.JPG | *.JPEG | *.TIF | *.TIFF)
        look "$file" >"$dir/text" || refuse 'this picture cannot be read'
        say 1 1 true <"$dir/text"
        ;;
    *) refuse 'only text, PDF files and pictures can be read here' ;;
    esac
    ;;
esac
