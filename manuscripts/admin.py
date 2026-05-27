from django.contrib import admin
from django.utils.html import format_html
from .models import Manuscript, ManuscriptImage

class ManuscriptImageInline(admin.TabularInline):
    model = ManuscriptImage
    extra = 0
    readonly_fields = ('image_preview',)

    def image_preview(self, obj):
        if obj.image:
            return format_html('<img src="{}" style="max-height: 100px;" />', obj.image.url)
        return 'No Image'
    image_preview.short_description = 'Preview'

@admin.register(Manuscript)
class ManuscriptAdmin(admin.ModelAdmin):
    list_display = ('title', 'project', 'uploaded_at')
    list_filter = ('project',)
    search_fields = ('title', 'description')
    inlines = [ManuscriptImageInline]

@admin.register(ManuscriptImage)
class ManuscriptImageAdmin(admin.ModelAdmin):
    list_display = ('id', 'manuscript', 'page_number', 'metadata_summary')
    list_filter = ('manuscript__project', 'manuscript')
    search_fields = ('manuscript__title',)

    def metadata_summary(self, obj):
        return str(obj.metadata)
    metadata_summary.short_description = 'Metadata JSON'
