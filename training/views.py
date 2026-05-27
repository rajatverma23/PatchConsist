from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import HttpResponse
from django.urls import reverse

from projects.models import Project
from manuscripts.models import ManuscriptImage
from labeling.models import LabelingFunction
from .models import TrainingDataset, TrainingRun
from .tasks import run_training_model_task

@login_required
def training_workspace(request):
    project_id = request.GET.get('project')
    if not project_id:
        first_project = Project.objects.filter(owner=request.user).first()
        if not first_project:
            messages.info(request, "Please create a project first.")
            return redirect('dashboard')
        return redirect(f"{reverse('training_workspace')}?project={first_project.id}")
        
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    lfs = project.labeling_functions.filter(active=True)
    runs = TrainingRun.objects.filter(dataset__project=project).order_by('-created_at')
    
    context = {
        'project': project,
        'active_project': project,
        'lfs': lfs,
        'runs': runs,
        'projects': Project.objects.filter(owner=request.user)
    }
    return render(request, 'training/workspace.html', context)

@login_required
def run_create(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    
    if request.method == 'POST':
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        spear_approach = request.POST.get('spear_approach', 'majority_vote')
        image_selection = request.POST.get('image_selection', 'all')
        selected_lf_ids = request.POST.getlist('selected_lfs')
        
        if not name or not selected_lf_ids:
            messages.error(request, "Dataset name and at least one labeling function are required.")
            return redirect(f"{reverse('training_workspace')}?project={project.id}")
            
        try:
            # 1. Create TrainingDataset
            dataset = TrainingDataset.objects.create(
                project=project,
                name=name,
                description=description
            )
            
            # Associate selected labeling functions
            lfs = LabelingFunction.objects.filter(id__in=selected_lf_ids, project=project)
            dataset.labeling_functions.set(lfs)
            
            # 2. Select Images based on criteria
            images = ManuscriptImage.objects.filter(manuscript__project=project)
            
            labelled_images = []
            unlabelled_images = []
            
            for img in images:
                is_labelled = img.annotations.all().exists()
                if image_selection == 'all':
                    if is_labelled:
                        labelled_images.append(img)
                    else:
                        unlabelled_images.append(img)
                elif image_selection == 'labelled' and is_labelled:
                    labelled_images.append(img)
                elif image_selection == 'unlabelled' and not is_labelled:
                    unlabelled_images.append(img)
                elif image_selection == 'gold':
                    is_gold = img.annotations.filter(is_gold=True).exists()
                    if is_gold:
                        labelled_images.append(img)
                        
            dataset.labelled_images.set(labelled_images)
            dataset.unlabelled_images.set(unlabelled_images)
            
            # 3. Create TrainingRun
            run = TrainingRun.objects.create(
                dataset=dataset,
                spear_approach=spear_approach,
                status='queued'
            )
            
            # 4. Trigger Celery Task
            run_training_model_task.delay(run.id)
            
            messages.success(request, f"Training run {run.id} queued successfully using {spear_approach}!")
            return redirect('run_detail', run_id=run.id)
            
        except Exception as e:
            messages.error(request, f"Error initializing training run: {str(e)}")
            
    return redirect(f"{reverse('training_workspace')}?project={project.id}")

@login_required
def run_detail(request, run_id):
    run = get_object_or_404(TrainingRun, id=run_id, dataset__project__owner=request.user)
    project = run.dataset.project
    
    context = {
        'run': run,
        'project': project,
        'active_project': project,
    }
    return render(request, 'training/run_detail.html', context)

@login_required
def run_detail_status(request, run_id):
    run = get_object_or_404(TrainingRun, id=run_id, dataset__project__owner=request.user)
    return render(request, 'training/_status_panel.html', {'run': run})
