class StripSubpathMiddleware:
    """Strips the /gbpaleo prefix from direct IP requests.
    Ngrok already strips it before forwarding; this handles direct access."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        prefix = '/gbpaleo'
        if request.path_info.startswith(prefix + '/') or request.path_info == prefix:
            stripped = request.path_info[len(prefix):] or '/'
            request.path_info = stripped
            request.META['PATH_INFO'] = stripped
            # Recalculate request.path to avoid doubled prefixes in redirects
            request.path = '%s%s' % (request.environ.get('SCRIPT_NAME', ''), request.path_info)
                
        return self.get_response(request)
