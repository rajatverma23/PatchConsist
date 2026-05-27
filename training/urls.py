from django.urls import path
from . import views

urlpatterns = [
    path('', views.training_workspace, name='training_workspace'),
    path('create/<int:project_id>/', views.run_create, name='run_create'),
    path('run/<int:run_id>/', views.run_detail, name='run_detail'),
    path('run/<int:run_id>/status/', views.run_detail_status, name='run_detail_status'),
]
