from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse, HttpResponseRedirect
from django.db import transaction
from django.urls import reverse

from projects.models import Project, ProjectLabel
from manuscripts.models import ManuscriptImage
from .models import LabelingFunction, LFExecutionResult
from services.lf_executor import execute_lf

import json

@login_required
def lf_list(request):
    project_id = request.GET.get('project')
    if not project_id:
        first_project = Project.objects.filter(owner=request.user).first()
        if not first_project:
            messages.info(request, "Please create a project first.")
            return redirect('dashboard')
        return redirect(f"{reverse('lf_list')}?project={first_project.id}")
        
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    lfs = project.labeling_functions.all()
    labels = project.labels.all()
    fields = project.fields.all()
    
    # Calculate statistics for active labeling functions dynamically
    images = ManuscriptImage.objects.filter(manuscript__project=project)
    total_images = images.count()
    
    lf_stats = {}
    if total_images > 0:
        # Precompute votes for conflict estimates
        votes = {img.id: [] for img in images}
        
        # Execute LFs on all images to get fresh stats
        for lf in lfs:
            if not lf.active:
                continue
                
            coverage_count = 0
            correct_count = 0
            gold_count = 0
            
            for img in images:
                res = execute_lf(lf, img)
                if not res['abstain']:
                    coverage_count += 1
                    votes[img.id].append(res['predicted_label'].id if res['predicted_label'] else None)
                    
                    # Check empirical accuracy against gold standard
                    gold_anno = img.annotations.filter(is_gold=True).first()
                    if gold_anno:
                        gold_count += 1
                        if res['predicted_label'] == gold_anno.label:
                            correct_count += 1
                            
            coverage = (coverage_count / total_images) * 100
            accuracy = (correct_count / gold_count * 100) if gold_count > 0 else None
            
            lf_stats[lf.id] = {
                'coverage': coverage,
                'accuracy': accuracy,
                'coverage_count': coverage_count,
                'gold_count': gold_count,
                'correct_count': correct_count,
                'conflict': 0.0  # calculated next
            }
            
        # Calculate conflicts
        for lf in lfs:
            if not lf.active or lf.id not in lf_stats:
                continue
                
            conflict_count = 0
            non_abstain_count = 0
            
            for img in images:
                res = execute_lf(lf, img)
                if not res['abstain']:
                    non_abstain_count += 1
                    # Check if there's any other LF that voted on this image with a different label
                    img_votes = votes[img.id]
                    voted_label = res['predicted_label'].id if res['predicted_label'] else None
                    if len(img_votes) > 1:
                        # If there exists a vote that is different
                        if any(v != voted_label for v in img_votes):
                            conflict_count += 1
                            
            lf_stats[lf.id]['conflict'] = (conflict_count / non_abstain_count * 100) if non_abstain_count > 0 else 0.0

    context = {
        'project': project,
        'active_project': project,
        'lfs': lfs,
        'labels': labels,
        'fields': fields,
        'lf_stats': lf_stats,
        'projects': Project.objects.filter(owner=request.user)
    }
    return render(request, 'labeling/lf_list.html', context)

@login_required
def lf_create(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    
    if request.method == 'POST':
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        target_label_id = request.POST.get('target_label')
        mode = request.POST.get('mode', 'rule')
        
        if not name or not target_label_id:
            messages.error(request, "Name and Target Label are required.")
            return redirect(f"{reverse('lf_list')}?project={project.id}")
            
        target_label = get_object_or_404(ProjectLabel, id=target_label_id, project=project)
        
        rules = []
        code = ""
        
        if mode == 'rule':
            # Extract rule builder inputs
            # Field: field_id, Operator: operator, Value: value
            field_ids = request.POST.getlist('rule_field')
            operators = request.POST.getlist('rule_operator')
            values = request.POST.getlist('rule_value')
            
            for i in range(len(field_ids)):
                if i < len(operators) and i < len(values) and field_ids[i]:
                    # Find field name
                    from projects.models import FieldDefinition
                    fd = get_object_or_404(FieldDefinition, id=field_ids[i], project=project)
                    rules.append({
                        'field': fd.name,
                        'operator': operators[i],
                        'value': values[i]
                    })
        elif mode == 'python':
            code = request.POST.get('code', '')
            if not code:
                # Provide a template if empty
                code = "def lf(metadata):\n    # Return the name of the script label, or None\n    return None"
                
        try:
            LabelingFunction.objects.create(
                project=project,
                name=name,
                description=description,
                target_label=target_label,
                mode=mode,
                rules=rules,
                code=code,
                created_by=request.user
            )
            messages.success(request, f"Labeling Function '{name}' created successfully!")
        except Exception as e:
            messages.error(request, f"Error creating labeling function: {str(e)}")
            
    return redirect(f"{reverse('lf_list')}?project={project.id}")

@login_required
def lf_toggle(request, lf_id):
    lf = get_object_or_404(LabelingFunction, id=lf_id, project__owner=request.user)
    lf.active = not lf.active
    lf.save()
    messages.success(request, f"Labeling Function '{lf.name}' status updated to {'Active' if lf.active else 'Inactive'}.")
    return redirect(f"{reverse('lf_list')}?project={lf.project.id}")

@login_required
def lf_delete(request, lf_id):
    lf = get_object_or_404(LabelingFunction, id=lf_id, project__owner=request.user)
    project_id = lf.project.id
    name = lf.name
    lf.delete()
    messages.success(request, f"Labeling Function '{name}' deleted successfully.")
    return redirect(f"{reverse('lf_list')}?project={project_id}")

@login_required
def lf_test(request, project_id):
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    images = ManuscriptImage.objects.filter(manuscript__project=project)
    
    selected_image_id = request.GET.get('image')
    selected_image = None
    if selected_image_id:
        selected_image = get_object_or_404(ManuscriptImage, id=selected_image_id, manuscript__project=project)
    else:
        selected_image = images.first()
        
    lfs = project.labeling_functions.filter(active=True)
    
    results = []
    has_conflict = False
    votes = []
    
    if selected_image:
        for lf in lfs:
            res = execute_lf(lf, selected_image)
            results.append({
                'lf': lf,
                'predicted_label': res['predicted_label'],
                'confidence': res['confidence'],
                'abstain': res['abstain'],
                'error_message': res['error_message'],
                'execution_time': res['execution_time']
            })
            if not res['abstain']:
                votes.append(res['predicted_label'].name if res['predicted_label'] else 'Unlabeled')
                
        # Check conflicts
        if len(set(votes)) > 1:
            has_conflict = True
            
    context = {
        'project': project,
        'active_project': project,
        'images': images,
        'selected_image': selected_image,
        'results': results,
        'has_conflict': has_conflict,
        'projects': Project.objects.filter(owner=request.user)
    }
    return render(request, 'labeling/lf_test.html', context)

import requests
import os

@login_required
def generate_lf_code(request, project_id):
    if request.method != 'POST':
        return JsonResponse({'error': 'Invalid request method.'}, status=405)
        
    project = get_object_or_404(Project, id=project_id, owner=request.user)
    
    try:
        data = json.loads(request.body)
        prompt = data.get('prompt')
        target_label_id = data.get('target_label')
        existing_code = data.get('existing_code', '').strip()
    except (ValueError, TypeError, KeyError):
        return JsonResponse({'error': 'Invalid JSON body.'}, status=400)
        
    if not prompt or not target_label_id:
        return JsonResponse({'error': 'Prompt and Target Label are required.'}, status=400)
        
    target_label = get_object_or_404(ProjectLabel, id=target_label_id, project=project)
    
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        return JsonResponse({
            'error': 'GROQ_API_KEY environment variable is not configured on the server. Please set the key to use the AI Generator.'
        }, status=400)
        
    system_prompt = (
        "You are an expert paleography labeling function generator.\n"
        "Generate a single Python function `lf(metadata)` that implements weak labeling rules.\n\n"
        "Rules for the function:\n"
        "1. Must be named `lf` and accept exactly one parameter: `metadata` (a dictionary of metadata fields).\n"
        "2. It must retrieve metadata keys case-insensitively (e.g. key `Region` might be retrieved as `metadata.get('Region', '')`).\n"
        "3. If the rules describe conditions that match the metadata, return the string '{target_label}'.\n"
        "4. If the conditions do not match, return None (to abstain).\n"
        "5. Never use 'import' statements (e.g. no `import os`, `import PIL`, `import numpy` etc.) as the sandboxed environment will reject imports. However, Pillow libraries (`Image`, `ImageFilter`, `ImageStat`, `ImageChops`, `ImageDraw`) and NumPy (`np`, `numpy`) are preloaded in the environment and can be used directly.\n"
        "6. The absolute image file path is passed in `metadata` with the key `'__image_path__'`. If you need to perform computer vision / image heuristics, open the image using `Image.open(metadata['__image_path__'])`.\n"
        "7. Handle potential type/runtime errors (e.g., if files are missing or values are empty, safely handle them inside try-except blocks to avoid crashing).\n"
        "8. Return ONLY the raw python code. Do not include markdown code block backticks (like ```python) or any other conversational text."
    ).format(target_label=target_label.name)
    
    # Check if we should refine existing code
    is_refinement = False
    if existing_code and "def lf(metadata):" in existing_code:
        # Ignore if it's just the default placeholder template
        placeholder_indicators = ["region = metadata.get('Region', '').strip().lower()", "if 'south india' in region and century <= 15:"]
        if not all(ind in existing_code for ind in placeholder_indicators):
            is_refinement = True

    if is_refinement:
        user_message = (
            f"Here is the existing Python code for the labeling function:\n"
            f"```python\n{existing_code}\n```\n\n"
            f"Please edit and refine this code according to the following instructions:\n"
            f"Instructions: {prompt}"
        )
    else:
        user_message = f"Create a labeling function for: {prompt}"
        
    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0.1
    }
    
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers=headers, timeout=10)
        if response.status_code != 200:
            return JsonResponse({'error': f"Groq API error (status {response.status_code}): {response.text}"}, status=500)
            
        res_data = response.json()
        code = res_data['choices'][0]['message']['content'].strip()
        
        # Clean markdown code block wraps
        if code.startswith("```python"):
            code = code[9:]
        elif code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
            
        code = code.strip()
        return JsonResponse({'code': code})
    except Exception as e:
        return JsonResponse({'error': f"Request failed: {str(e)}"}, status=500)

@login_required
def lf_edit(request, lf_id):
    lf = get_object_or_404(LabelingFunction, id=lf_id, project__owner=request.user)
    project = lf.project
    
    if request.method == 'POST':
        name = request.POST.get('name')
        description = request.POST.get('description', '')
        target_label_id = request.POST.get('target_label')
        mode = request.POST.get('mode', 'rule')
        
        if not name or not target_label_id:
            messages.error(request, "Name and Target Label are required.")
            return redirect(f"{reverse('lf_list')}?project={project.id}")
            
        target_label = get_object_or_404(ProjectLabel, id=target_label_id, project=project)
        
        rules = []
        code = ""
        
        if mode == 'rule':
            # Extract rule builder inputs
            field_ids = request.POST.getlist('rule_field')
            operators = request.POST.getlist('rule_operator')
            values = request.POST.getlist('rule_value')
            
            for i in range(len(field_ids)):
                if i < len(operators) and i < len(values) and field_ids[i]:
                    from projects.models import FieldDefinition
                    fd = get_object_or_404(FieldDefinition, id=field_ids[i], project=project)
                    rules.append({
                        'field': fd.name,
                        'operator': operators[i],
                        'value': values[i]
                    })
        elif mode == 'python':
            code = request.POST.get('code', '')
            if not code:
                code = "def lf(metadata):\n    return None"
                
        try:
            lf.name = name
            lf.description = description
            lf.target_label = target_label
            lf.mode = mode
            lf.rules = rules
            lf.code = code
            lf.version += 1
            lf.save()
            
            # Clear cached execution results for this LF so that they get re-evaluated freshly
            lf.execution_results.all().delete()
            
            messages.success(request, f"Labeling Function '{name}' updated successfully!")
        except Exception as e:
            messages.error(request, f"Error updating labeling function: {str(e)}")
            
    return redirect(f"{reverse('lf_list')}?project={project.id}")
