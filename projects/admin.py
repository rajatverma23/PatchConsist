from django.contrib import admin
from .models import Project, ProjectLabel, FieldDefinition

class ProjectLabelInline(admin.TabularInline):
    model = ProjectLabel
    extra = 1

class FieldDefinitionInline(admin.TabularInline):
    model = FieldDefinition
    extra = 1

@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ('name', 'owner', 'created_at')
    search_fields = ('name', 'description')
    inlines = [ProjectLabelInline, FieldDefinitionInline]

@admin.register(ProjectLabel)
class ProjectLabelAdmin(admin.ModelAdmin):
    list_display = ('name', 'project', 'color')
    list_filter = ('project',)
    search_fields = ('name',)

@admin.register(FieldDefinition)
class FieldDefinitionAdmin(admin.ModelAdmin):
    list_display = ('name', 'project', 'field_type', 'required', 'display_order')
    list_filter = ('project', 'field_type')
    search_fields = ('name',)
