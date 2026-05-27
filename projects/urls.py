from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('projects/', views.project_list, name='project_list'),
    path('projects/create/', views.project_create, name='project_create'),
    path('projects/<int:project_id>/settings/', views.project_settings, name='project_settings'),
    path('projects/<int:project_id>/settings/labels/add/', views.add_label, name='add_label'),
    path('projects/<int:project_id>/settings/labels/<int:label_id>/delete/', views.delete_label, name='delete_label'),
    path('projects/<int:project_id>/settings/fields/add/', views.add_field, name='add_field'),
    path('projects/<int:project_id>/settings/fields/<int:field_id>/delete/', views.delete_field, name='delete_field'),
]
