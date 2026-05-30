"""
WSGI config for gyanbharatam_paleography project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/4.2/howto/deployment/wsgi/
"""

import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'gyanbharatam_paleography.settings')

class SubpathWSGIMiddleware:
    """WSGI middleware to strip subpath prefix from PATH_INFO and populate SCRIPT_NAME.
    This ensures that Django (and StaticFilesHandler) correctly handle URL resolution
    and path construction without prefix doubling in development."""

    def __init__(self, app, prefix='/gbpaleo'):
        self.app = app
        self.prefix = prefix

    def __call__(self, environ, start_response):
        path = environ.get('PATH_INFO', '')
        if path.startswith(self.prefix + '/') or path == self.prefix:
            environ['PATH_INFO'] = path[len(self.prefix):] or '/'
            environ['SCRIPT_NAME'] = self.prefix
        return self.app(environ, start_response)

application = SubpathWSGIMiddleware(get_wsgi_application())
