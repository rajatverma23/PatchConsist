from django.urls import path
from . import views

urlpatterns = [
    path('', views.lf_list, name='lf_list'),
    path('create/<int:project_id>/', views.lf_create, name='lf_create'),
    path('<int:lf_id>/toggle/', views.lf_toggle, name='lf_toggle'),
    path('<int:lf_id>/delete/', views.lf_delete, name='lf_delete'),
    path('test/<int:project_id>/', views.lf_test, name='lf_test'),
    path('generate-code/<int:project_id>/', views.generate_lf_code, name='generate_lf_code'),
    path('<int:lf_id>/edit/', views.lf_edit, name='lf_edit'),
]
