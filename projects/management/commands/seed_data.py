import os
import io
from PIL import Image, ImageDraw
from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from django.core.files.base import ContentFile

from projects.models import Project, ProjectLabel, FieldDefinition
from manuscripts.models import Manuscript, ManuscriptImage
from annotations.models import Annotation
from labeling.models import LabelingFunction

class Command(BaseCommand):
    help = 'Seeds sample projects, manuscripts, and annotations for gyanbharatam-paleography'

    def handle(self, *args, **kwargs):
        self.stdout.write("Seeding database...")
        
        # 1. Create or get admin user
        admin_user, created = User.objects.get_or_create(username='admin')
        if created:
            admin_user.set_password('admin123')
            admin_user.is_superuser = True
            admin_user.is_staff = True
            admin_user.save()
            self.stdout.write("Created seed user: admin / admin123")
        else:
            self.stdout.write("User 'admin' already exists.")
            
        # 2. Create sample project
        project, p_created = Project.objects.get_or_create(
            name="Sample Paleography Project",
            defaults={
                'description': "Demonstration project containing palm-leaf manuscript folios of Devanagari, Grantha and Nandinagari scripts.",
                'owner': admin_user
            }
        )
        if p_created:
            self.stdout.write(f"Created project: {project.name}")
        else:
            self.stdout.write(f"Project '{project.name}' already exists.")
            
        # 3. Create script labels (Grantha, Nandinagari, Devanagari)
        l_grantha, _ = ProjectLabel.objects.get_or_create(project=project, name="Grantha", defaults={'color': "#10b981", 'description': "Grantha script"})
        l_nandinagari, _ = ProjectLabel.objects.get_or_create(project=project, name="Nandinagari", defaults={'color': "#f59e0b", 'description': "Nandinagari script"})
        l_devanagari, _ = ProjectLabel.objects.get_or_create(project=project, name="Devanagari", defaults={'color': "#3b82f6", 'description': "Devanagari script"})
        
        # 4. Create metadata field definitions
        f_region, _ = FieldDefinition.objects.get_or_create(project=project, name="Region", defaults={'field_type': "text", 'display_order': 1})
        f_century, _ = FieldDefinition.objects.get_or_create(project=project, name="Century", defaults={'field_type': "number", 'display_order': 2})
        f_material, _ = FieldDefinition.objects.get_or_create(project=project, name="Material", defaults={'field_type': "dropdown", 'allowed_options': "Palm Leaf,Paper,Copper Plate", 'display_order': 3})
        
        # 5. Create manuscripts and images with mock images
        manuscript, m_created = Manuscript.objects.get_or_create(
            project=project,
            title="Rigveda Collection",
            defaults={'description': "Seed manuscript collection of Rigveda containing multiple folios."}
        )
        
        def create_mock_png(title_text):
            img = Image.new('RGB', (800, 250), color=(245, 222, 179))  # Wheat/Palm-leaf color
            d = ImageDraw.Draw(img)
            # Draw border
            d.rectangle([(10, 10), (790, 240)], outline=(120, 90, 60), width=3)
            # Draw line guidelines
            for y in [70, 120, 170]:
                d.line([(30, y), (770, y)], fill=(200, 180, 150), width=1)
            # Draw script title text
            d.text((50, 95), f"GYANBHARATAM MANUSCRIPT FOLIO - {title_text}", fill=(60, 40, 20))
            d.text((50, 145), "Sanskrit script paleography training instance...", fill=(80, 60, 40))
            
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            return ContentFile(buf.getvalue(), name=f"{title_text.lower().replace(' ', '_')}.png")

        # Add 3 folios
        img_devanagari, img_dev_created = ManuscriptImage.objects.get_or_create(
            manuscript=manuscript,
            page_number=1,
            defaults={
                'image': create_mock_png("DEVANAGARI PAGE"),
                'metadata': {"Region": "North India", "Century": 17, "Material": "Palm Leaf"}
            }
        )
        img_grantha, img_g_created = ManuscriptImage.objects.get_or_create(
            manuscript=manuscript,
            page_number=2,
            defaults={
                'image': create_mock_png("GRANTHA PAGE"),
                'metadata': {"Region": "South India", "Century": 14, "Material": "Palm Leaf"}
            }
        )
        img_nandinagari, img_n_created = ManuscriptImage.objects.get_or_create(
            manuscript=manuscript,
            page_number=3,
            defaults={
                'image': create_mock_png("NANDINAGARI PAGE"),
                'metadata': {"Region": "Deccan", "Century": 16, "Material": "Palm Leaf"}
            }
        )
        
        # 6. Add gold standard annotation for Devanagari page
        Annotation.objects.get_or_create(
            image=img_devanagari,
            is_gold=True,
            defaults={
                'label': l_devanagari,
                'confidence': 1.0,
                'annotator': admin_user,
                'notes': "Verified Devanagari folio page from North India."
            }
        )
        
        # 7. Add labeling functions
        # LF 1: Rule-builder LF for South India -> Grantha
        LabelingFunction.objects.get_or_create(
            project=project,
            name="lf_region_south_india",
            defaults={
                'description': "Rule-builder labeling function mapping Region = South India to Grantha.",
                'mode': "rule",
                'target_label': l_grantha,
                'rules': [{"field": "Region", "operator": "equals", "value": "South India"}],
                'created_by': admin_user,
                'active': True
            }
        )
        
        # LF 2: Python LF for Century <= 15 -> Grantha
        code_str = (
            "def lf(metadata):\n"
            "    century = float(metadata.get('Century', 0) or 0)\n"
            "    if century <= 15:\n"
            "        return 'Grantha'\n"
            "    return None"
        )
        LabelingFunction.objects.get_or_create(
            project=project,
            name="lf_century_south",
            defaults={
                'description': "Python labeling function checking if century is 15 or older.",
                'mode': "python",
                'target_label': l_grantha,
                'code': code_str,
                'created_by': admin_user,
                'active': True
            }
        )
        
        # LF 3: Rule-builder LF for Region = Deccan -> Nandinagari
        LabelingFunction.objects.get_or_create(
            project=project,
            name="lf_region_deccan",
            defaults={
                'description': "Rule-builder mapping Region = Deccan to Nandinagari.",
                'mode': "rule",
                'target_label': l_nandinagari,
                'rules': [{"field": "Region", "operator": "equals", "value": "Deccan"}],
                'created_by': admin_user,
                'active': True
            }
        )
        
        self.stdout.write(self.style.SUCCESS("Database seeded successfully with default paleography project, 3 folios, gold label, and 3 active labeling functions!"))
