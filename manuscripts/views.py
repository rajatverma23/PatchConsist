from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db import transaction
from django.urls import reverse
from django.core.paginator import Paginator

from projects.models import Project, FieldDefinition, ProjectLabel
from .models import Manuscript, ManuscriptImage
from services.pdf_extractor import extract_pdf_pages
from annotations.models import Annotation

@login_required
def manuscript_workspace(request):
    project_id = request.GET.get('project')
    if not project_id:
        # Get user's first project
        first_project = Project.objects.filter(owner=request.user).first()
        if not first_project:
            messages.info(request, "Please create a project first.")
            return redirect('dashboard')
        return redirect(f"{reverse('manuscript_workspace')}?project={first_project.id}")
        
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    manuscripts = project.manuscripts.all()
    
    # Filter images
    images_queryset = ManuscriptImage.objects.filter(manuscript__project=project).order_by('manuscript__title', 'page_number')
    
    filter_status = request.GET.get('status')
    if filter_status == 'annotated':
        images_queryset = images_queryset.filter(annotations__isnull=False).distinct()
    elif filter_status == 'unannotated':
        images_queryset = images_queryset.filter(annotations__isnull=True)
    elif filter_status == 'gold':
        images_queryset = images_queryset.filter(annotations__is_gold=True).distinct()
        
    total_images_count = images_queryset.count()
    
    # Pagination
    paginator = Paginator(images_queryset, 24)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    context = {
        'project': project,
        'active_project': project,
        'manuscripts': manuscripts,
        'images': page_obj,
        'total_images_count': total_images_count,
        'filter_status': filter_status,
        'projects': Project.objects.filter(owner=request.user)
    }
    return render(request, 'manuscripts/workspace.html', context)

@login_required
def manuscript_upload(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    
    if request.method == 'POST':
        title = request.POST.get('title')
        description = request.POST.get('description', '')
        uploaded_file = request.FILES.get('file')
        
        if not title or not uploaded_file:
            messages.error(request, "Title and File are required.")
            return redirect(f"{reverse('manuscript_workspace')}?project={project.id}")
            
        try:
            with transaction.atomic():
                manuscript = Manuscript.objects.create(
                    project=project,
                    title=title,
                    description=description,
                    file=uploaded_file
                )
                
                filename = uploaded_file.name.lower()
                if filename.endswith('.pdf'):
                    # PDF manuscript: extract pages
                    extract_pdf_pages(manuscript)
                    messages.success(request, f"Manuscript '{title}' uploaded successfully! Pages extracted.")
                else:
                    # Single image file
                    ManuscriptImage.objects.create(
                        manuscript=manuscript,
                        page_number=1,
                        image=uploaded_file
                    )
                    messages.success(request, f"Image '{title}' uploaded successfully!")
                    
        except Exception as e:
            messages.error(request, f"Error processing file: {str(e)}")
            
    return redirect(f"{reverse('manuscript_workspace')}?project={project.id}")

@login_required
def image_detail(request, image_id):
    image = get_object_or_404(ManuscriptImage, id=image_id, manuscript__project__owner=request.user)
    project = image.manuscript.project
    fields = project.fields.all()
    labels = project.labels.all()
    annotations = image.annotations.all()
    gold_annotation = annotations.filter(is_gold=True).first()
    
    # Prepare metadata fields list with saved values
    field_data = []
    for field in fields:
        saved_value = image.metadata.get(field.name, '')
        
        # Split dropdown options
        options = []
        if field.field_type in ['dropdown', 'multi-select'] and field.allowed_options:
            options = [opt.strip() for opt in field.allowed_options.split(',') if opt.strip()]
            
        field_data.append({
            'definition': field,
            'value': saved_value,
            'options': options,
        })
        
    context = {
        'image': image,
        'project': project,
        'active_project': project,
        'field_data': field_data,
        'labels': labels,
        'annotations': annotations,
        'gold_annotation': gold_annotation,
    }
    return render(request, 'manuscripts/detail.html', context)

@login_required
def save_image_metadata(request, image_id):
    image = get_object_or_404(ManuscriptImage, id=image_id, manuscript__project__owner=request.user)
    project = image.manuscript.project
    fields = project.fields.all()
    
    if request.method == 'POST':
        metadata = {}
        for field in fields:
            # Handle multiple selects vs standard text/dropdown
            if field.field_type == 'multi-select':
                val = request.POST.getlist(f"field_{field.id}")
            else:
                val = request.POST.get(f"field_{field.id}", '')
                
            metadata[field.name] = val
            
        image.metadata = metadata
        image.save()
        messages.success(request, "Image metadata updated successfully.")
        
    return redirect('image_detail', image_id=image.id)
