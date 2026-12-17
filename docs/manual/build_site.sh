#!/bin/sh
# Build the manual, and a copy in docs/_build/site with only the files that a web server needs.
set -e
cd "$(dirname "$0")/../.."
rm -rf docs/_build
sphinx-build -q -W -d docs/_build/cache docs/manual docs/_build/html
cp -R docs/_build/html docs/_build/site
cd docs/_build/site
rm -rf .buildinfo objects.inv _static/locales _static/images _static/*macros.html
find . -name "*.map" -delete
[ ! -d _images ] || mv _images images
mv _static static  # some web hosts reserve names that begin with _
find . \( -name "*.html" -o -name "*.js" \) -exec perl -pi -e 's/\b_(static|images)\//$1\//g' {} +
echo "docs/_build/site is ready"
