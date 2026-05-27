from django.contrib import admin
from .models import Annotation

@admin.register(Annotation)
class AnnotationAdmin(admin.ModelAdmin):
    list_display = ('id', 'image', 'label', 'annotator', 'confidence', 'is_gold', 'timestamp')
    list_filter = ('is_gold', 'annotator', 'label__project')
    search_fields = ('notes', 'image__manuscript__title')
