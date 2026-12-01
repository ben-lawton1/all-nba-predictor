# Container that serves the results web page (code/web/) on port 80.
# Build: docker build -t allnba .
# Run:   docker run --rm -d -p 127.0.0.1:8123:80 --name allnba-web allnba
# The page only shows results that are already committed (graphs and numbers),
# so the analysis scripts do not run here; see the README to re-run them.

# Small web server image
FROM nginx:latest

# The page and its styles and scripts go at the site root.
COPY code/web/ /usr/share/nginx/html/

# The graphs go at /docs/figures, which is where the page's ../../docs/figures links point.
COPY docs/figures/ /usr/share/nginx/html/docs/figures/

# nginx listens on port 80 inside the container (what the Discovery service expects).
EXPOSE 80
