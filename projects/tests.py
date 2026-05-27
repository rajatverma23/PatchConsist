from django.test import TestCase
from django.contrib.auth.models import User
from PIL import Image
import io
from django.core.files.base import ContentFile

from projects.models import Project, ProjectLabel, FieldDefinition
from manuscripts.models import Manuscript, ManuscriptImage
from annotations.models import Annotation
from labeling.models import LabelingFunction
from services.lf_executor import execute_lf
from services.spear_runner import run_majority_vote, run_cage_model

class PaleographyTestCase(TestCase):
    def setUp(self):
        # Create user
        self.user = User.objects.create_user(username='testuser', password='password123')
        
        # Create project
        self.project = Project.objects.create(name="Grantha vs Devanagari", owner=self.user)
        
        # Create labels
        self.lbl_grantha = ProjectLabel.objects.create(project=self.project, name="Grantha", color="#111111")
        self.lbl_devanagari = ProjectLabel.objects.create(project=self.project, name="Devanagari", color="#222222")
        
        # Create manuscript
        self.manuscript = Manuscript.objects.create(project=self.project, title="Manuscript A")
        
        # Generate dummy image file
        buf = io.BytesIO()
        Image.new('RGB', (100, 100), color='white').save(buf, format='PNG')
        dummy_file = ContentFile(buf.getvalue(), name="test.png")
        
        # Create manuscript images
        self.image1 = ManuscriptImage.objects.create(
            manuscript=self.manuscript,
            page_number=1,
            image=dummy_file,
            metadata={"Region": "South India", "Century": 14, "Material": "Palm Leaf"}
        )
        self.image2 = ManuscriptImage.objects.create(
            manuscript=self.manuscript,
            page_number=2,
            image=dummy_file,
            metadata={"Region": "North India", "Century": 17, "Material": "Paper"}
        )

    def test_gold_annotation_exclusivity(self):
        """
        Verify that marking one annotation as gold automatically marks
        others for the same image as false.
        """
        # Create first annotation and make it gold
        anno1 = Annotation.objects.create(
            image=self.image1,
            label=self.lbl_grantha,
            annotator=self.user,
            is_gold=True
        )
        self.assertTrue(anno1.is_gold)
        
        # Create second annotation and make it gold
        anno2 = Annotation.objects.create(
            image=self.image1,
            label=self.lbl_devanagari,
            annotator=self.user,
            is_gold=True
        )
        
        # Reload anno1
        anno1.refresh_from_db()
        self.assertFalse(anno1.is_gold)
        self.assertTrue(anno2.is_gold)

    def test_rule_labeling_functions(self):
        """
        Test that rule builder LFs are evaluated correctly.
        """
        # 1. Equals rule
        lf_region = LabelingFunction.objects.create(
            project=self.project,
            name="lf_region_south",
            target_label=self.lbl_grantha,
            mode='rule',
            rules=[{"field": "Region", "operator": "equals", "value": "South India"}],
            created_by=self.user
        )
        res = execute_lf(lf_region, self.image1)
        self.assertFalse(res['abstain'])
        self.assertEqual(res['predicted_label'], self.lbl_grantha)
        
        res2 = execute_lf(lf_region, self.image2)
        self.assertTrue(res2['abstain'])

        # 2. In range rule
        lf_century = LabelingFunction.objects.create(
            project=self.project,
            name="lf_century_old",
            target_label=self.lbl_grantha,
            mode='rule',
            rules=[{"field": "Century", "operator": "in_range", "value": "12-15"}],
            created_by=self.user
        )
        res3 = execute_lf(lf_century, self.image1) # century is 14
        self.assertFalse(res3['abstain'])
        self.assertEqual(res3['predicted_label'], self.lbl_grantha)
        
        res4 = execute_lf(lf_century, self.image2) # century is 17
        self.assertTrue(res4['abstain'])

    def test_python_labeling_functions(self):
        """
        Test that Python labeling functions execute correctly and safely.
        """
        # Valid Python code
        code = (
            "def lf(metadata):\n"
            "    century = float(metadata.get('Century', 0) or 0)\n"
            "    if century <= 15:\n"
            "        return 'Grantha'\n"
            "    return None"
        )
        lf_py = LabelingFunction.objects.create(
            project=self.project,
            name="lf_py_century",
            target_label=self.lbl_grantha,
            mode='python',
            code=code,
            created_by=self.user
        )
        
        res = execute_lf(lf_py, self.image1) # century 14
        self.assertFalse(res['abstain'])
        self.assertEqual(res['predicted_label'], self.lbl_grantha)
        
        res2 = execute_lf(lf_py, self.image2) # century 17
        self.assertTrue(res2['abstain'])
        
        # Test malicious import attempt
        code_malicious = (
            "def lf(metadata):\n"
            "    import os\n"
            "    return 'Grantha'"
        )
        lf_malicious = LabelingFunction.objects.create(
            project=self.project,
            name="lf_malicious",
            target_label=self.lbl_grantha,
            mode='python',
            code=code_malicious,
            created_by=self.user
        )
        res_mal = execute_lf(lf_malicious, self.image1)
        self.assertTrue(res_mal['abstain'])
        self.assertIn("Runtime error", res_mal['error_message'])

    def test_spear_majority_vote(self):
        """
        Test Majority Vote aggregator.
        """
        lf1 = LabelingFunction.objects.create(
            project=self.project,
            name="lf_mv_1",
            target_label=self.lbl_grantha,
            mode='rule',
            rules=[{"field": "Region", "operator": "equals", "value": "South India"}],
            created_by=self.user
        )
        
        predictions = run_majority_vote(self.project, [self.image1, self.image2], [lf1])
        self.assertEqual(len(predictions), 2)
        
        # Image 1 (South India) should be predicted as Grantha
        pred1 = next(p for p in predictions if p['image'] == self.image1)
        self.assertEqual(pred1['predicted_label'], self.lbl_grantha)
        self.assertEqual(pred1['probability'], 1.0)
        
        # Image 2 (North India) should be abstained
        pred2 = next(p for p in predictions if p['image'] == self.image2)
        self.assertIsNone(pred2['predicted_label'])
        self.assertEqual(pred2['probability'], 0.0)

    def test_spear_cage_model(self):
        """
        Test SPEAR CAGE aggregation model.
        """
        lf1 = LabelingFunction.objects.create(
            project=self.project,
            name="lf_cage_1",
            target_label=self.lbl_grantha,
            mode='rule',
            rules=[{"field": "Region", "operator": "equals", "value": "South India"}],
            created_by=self.user
        )
        lf2 = LabelingFunction.objects.create(
            project=self.project,
            name="lf_cage_2",
            target_label=self.lbl_devanagari,
            mode='rule',
            rules=[{"field": "Region", "operator": "equals", "value": "North India"}],
            created_by=self.user
        )
        
        predictions = run_cage_model(self.project, [self.image1, self.image2], [lf1, lf2], n_epochs=2, lr=0.01)
        self.assertEqual(len(predictions), 2)
        
        # Verify prediction results structure
        pred1 = predictions[0]
        self.assertIn('predicted_label', pred1)
        self.assertIn('probability', pred1)
        self.assertIn('top_k', pred1)
        self.assertIn('lf_votes', pred1)

    def test_lf_edit_view(self):
        """
        Verify that POSTing to the edit view updates the labeling function
        and clears past results.
        """
        # Create labeling function
        lf = LabelingFunction.objects.create(
            project=self.project,
            name="lf_to_be_edited",
            target_label=self.lbl_grantha,
            mode='python',
            code="def lf(metadata):\n    return None",
            created_by=self.user
        )
        
        # Populate dummy execution result
        from labeling.models import LFExecutionResult
        res = LFExecutionResult.objects.create(
            image=self.image1,
            lf=lf,
            predicted_label=None,
            abstain=True
        )
        self.assertEqual(LFExecutionResult.objects.filter(lf=lf).count(), 1)
        
        # Log in test client
        self.client.login(username='testuser', password='password123')
        
        # Post edits
        url = f"/labeling/{lf.id}/edit/"
        response = self.client.post(url, {
            'name': 'lf_edited_name',
            'description': 'Updated description',
            'target_label': self.lbl_devanagari.id,
            'mode': 'python',
            'code': 'def lf(metadata):\n    return "Devanagari"'
        })
        
        # Assert redirect back
        self.assertEqual(response.status_code, 302)
        
        # Reload lf from DB and verify updates
        lf.refresh_from_db()
        self.assertEqual(lf.name, 'lf_edited_name')
        self.assertEqual(lf.description, 'Updated description')
        self.assertEqual(lf.target_label, self.lbl_devanagari)
        self.assertEqual(lf.code, 'def lf(metadata):\n    return "Devanagari"')
        self.assertEqual(lf.version, 2) # Version auto-incremented
        
        # Past execution results must be cleared on edit
        self.assertEqual(LFExecutionResult.objects.filter(lf=lf).count(), 0)

    def test_python_lf_cv_support(self):
        """
        Verify that Python LFs can access Pillow's Image and NumPy in the sandbox,
        and receive the correct absolute path of the image.
        """
        code = (
            "def lf(metadata):\n"
            "    img_path = metadata.get('__image_path__')\n"
            "    if img_path:\n"
            "        img = Image.open(img_path)\n"
            "        # Convert image to numpy array\n"
            "        arr = np.array(img)\n"
            "        if arr.shape[0] > 0:\n"
            "            return 'Grantha'\n"
            "    return None"
        )
        lf_cv = LabelingFunction.objects.create(
            project=self.project,
            name="lf_cv_pillow",
            target_label=self.lbl_grantha,
            mode='python',
            code=code,
            created_by=self.user
        )
        
        res = execute_lf(lf_cv, self.image1)
        self.assertFalse(res['abstain'])
        self.assertEqual(res['predicted_label'], self.lbl_grantha)
