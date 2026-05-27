from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import HttpResponse, HttpResponseRedirect
from django.urls import reverse
from django.db.models import Count

from .models import Project, ProjectLabel, FieldDefinition
from manuscripts.models import Manuscript, ManuscriptImage
from training.models import TrainingRun
from annotations.models import Annotation

@login_required
def dashboard(request):
    user_projects = Project.objects.filter(owner=request.user)
    
    # Global stats
    total_projects = user_projects.count()
    total_manuscripts = Manuscript.objects.filter(project__owner=request.user).count()
    total_images = ManuscriptImage.objects.filter(manuscript__project__owner=request.user).count()
    total_annotations = Annotation.objects.filter(image__manuscript__project__owner=request.user).count()
    gold_annotations = Annotation.objects.filter(image__manuscript__project__owner=request.user, is_gold=True).count()
    
    recent_runs = TrainingRun.objects.filter(dataset__project__owner=request.user).order_by('-created_at')[:5]
    
    context = {
        'total_projects': total_projects,
        'total_manuscripts': total_manuscripts,
        'total_images': total_images,
        'total_annotations': total_annotations,
        'gold_annotations': gold_annotations,
        'projects': user_projects,
        'recent_runs': recent_runs,
    }
    return render(request, 'dashboard.html', context)

@login_required
def project_list(request):
    projects = Project.objects.filter(owner=request.user).annotate(
        manuscript_count=Count('manuscripts', distinct=True),
        label_count=Count('labels', distinct=True)
    )
    return render(request, 'projects/list.html', {'projects': projects})

@login_required
def project_create(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        if not name:
            messages.error(request, "Project name is required.")
            return redirect('project_list')
        
        project = Project.objects.create(
            name=name,
            description=description,
            owner=request.user
        )
        
        # Seed default labels and fields for a Grantha vs Nandinagari vs Devanagari detection
        ProjectLabel.objects.create(project=project, name="Grantha", color="#10b981", description="Grantha script class")
        ProjectLabel.objects.create(project=project, name="Nandinagari", color="#f59e0b", description="Nandinagari script class")
        ProjectLabel.objects.create(project=project, name="Devanagari", color="#3b82f6", description="Devanagari script class")
        
        # Default paleography fields
        FieldDefinition.objects.create(project=project, name="Script/Lipi", field_type="dropdown", allowed_options="Grantha,Nandinagari,Devanagari", display_order=1)
        FieldDefinition.objects.create(project=project, name="Region", field_type="text", display_order=2)
        FieldDefinition.objects.create(project=project, name="Century", field_type="number", display_order=3)
        FieldDefinition.objects.create(project=project, name="Material", field_type="dropdown", allowed_options="Palm Leaf,Paper,Copper Plate", display_order=4)
        FieldDefinition.objects.create(project=project, name="Language", field_type="text", display_order=5)

        messages.success(request, f"Project '{project.name}' created with default script labels and fields!")
        return redirect('project_settings', project_id=project.id)
    return redirect('project_list')

@login_required
def project_settings(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    labels = project.labels.all()
    fields = project.fields.all()
    
    context = {
        'project': project,
        'active_project': project,
        'labels': labels,
        'fields': fields,
        'field_types': FieldDefinition.FIELD_TYPE_CHOICES
    }
    return render(request, 'projects/settings.html', context)

@login_required
def add_label(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    if request.method == 'POST':
        name = request.POST.get('name')
        color = request.POST.get('color', '#3b82f6')
        description = request.POST.get('description', '')
        
        if not name:
            messages.error(request, "Label name is required.")
        else:
            try:
                ProjectLabel.objects.create(
                    project=project,
                    name=name,
                    color=color,
                    description=description
                )
                messages.success(request, f"Label '{name}' added successfully.")
            except Exception as e:
                messages.error(request, f"Error adding label: {str(e)}")
                
    return redirect('project_settings', project_id=project.id)

@login_required
def delete_label(request, project_id, label_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    label = get_object_or_404(ProjectLabel, id=label_id, project=project)
    name = label.name
    label.delete()
    messages.success(request, f"Label '{name}' deleted.")
    return redirect('project_settings', project_id=project.id)

@login_required
def add_field(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    if request.method == 'POST':
        name = request.POST.get('name')
        field_type = request.POST.get('field_type')
        allowed_options = request.POST.get('allowed_options', '')
        required = request.POST.get('required') == 'on'
        display_order = request.POST.get('display_order', 0)
        
        if not name or not field_type:
            messages.error(request, "Field name and type are required.")
        else:
            try:
                FieldDefinition.objects.create(
                    project=project,
                    name=name,
                    field_type=field_type,
                    allowed_options=allowed_options,
                    required=required,
                    display_order=int(display_order)
                )
                messages.success(request, f"Field '{name}' added successfully.")
            except Exception as e:
                messages.error(request, f"Error adding field: {str(e)}")
                
    return redirect('project_settings', project_id=project.id)

@login_required
def delete_field(request, project_id, field_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    field = get_object_or_404(FieldDefinition, id=field_id, project=project)
    name = field.name
    field.delete()
    messages.success(request, f"Field '{name}' deleted.")
    return redirect('project_settings', project_id=project.id)
