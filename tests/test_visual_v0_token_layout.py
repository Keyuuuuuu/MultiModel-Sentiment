"""Synthetic metadata geometry only; no real visual inference or old QA."""
import copy
import math
import unittest
from analysis.interpretability.visual_v0_token_layout import (
    ENCODER,POOLED,CLASSIFIER,build_visual_v0_token_layout,locate_visual_v0_hook_element,model_patch_for_token)

def inputs(hook=ENCODER):
    return dict(sample_ids=['fixture-A','fixture-B'],frame_mask=[[True,False,True,False],[False,True,False,True]],
        frame_times_s=[[.2,0.,.2,0.],[0.,.1,0.,.9]],prepared_duration_s=[1.,1.],
        hook_name=hook,hook_shape={ENCODER:[4,197,768],POOLED:[4,768],CLASSIFIER:[2,4]}[hook],input_kind='raw_frames')

class TokenLayoutTests(unittest.TestCase):
    def test_sparse_batch_row_major_and_padded_frames_not_mapped(self):
        layout=build_visual_v0_token_layout(**inputs())
        actual=[(r['sample_id'],r['prepared_frame_index'],r['prepared_frame_time_s']) for r in layout['flattened_valid_frames']]
        self.assertEqual(actual,[('fixture-A',0,.2),('fixture-A',2,.2),('fixture-B',1,.1),('fixture-B',3,.9)])
        hit=locate_visual_v0_hook_element(layout,[2,15,767])
        self.assertEqual((hit['sample_index'],hit['prepared_frame_index'],hit['prepared_frame_time_s']),(1,1,.1))
        self.assertEqual(hit['patch']['model_pixel_box_xyxy'],[0,16,16,32])
        self.assertFalse(hit['scope']['real_parent_bound'])
        self.assertFalse(hit['scope']['physical_or_global_AV_verified'])

    def test_duplicate_times_retain_separate_indices(self):
        layout=build_visual_v0_token_layout(**inputs())
        a,b=[locate_visual_v0_hook_element(layout,[i,1,0]) for i in (0,1)]
        self.assertEqual(a['prepared_frame_time_s'],b['prepared_frame_time_s'])
        self.assertNotEqual(a['prepared_frame_index'],b['prepared_frame_index'])

    def test_cls_and_patch_corner_boundaries_and_no_original_image_box(self):
        cls=model_patch_for_token(0)
        self.assertIsNone(cls['model_pixel_box_xyxy']);self.assertFalse(cls['local_spatial_patch'])
        self.assertEqual(model_patch_for_token(1)['model_pixel_box_xyxy'],[0,0,16,16])
        self.assertEqual(model_patch_for_token(196)['model_pixel_box_xyxy'],[208,208,224,224])
        self.assertTrue(model_patch_for_token(196)['token_receptive_field_is_not_limited_to_patch'])
        for bad in (-1,197,True,1.0):
            with self.subTest(token=bad),self.assertRaises(ValueError):model_patch_for_token(bad)

    def test_pooled_hook_has_frame_but_no_patch_and_classifier_has_neither(self):
        pooled=locate_visual_v0_hook_element(build_visual_v0_token_layout(**inputs(POOLED)),[3,12])
        self.assertEqual(pooled['prepared_frame_index'],3);self.assertIsNone(pooled['patch'])
        output=locate_visual_v0_hook_element(build_visual_v0_token_layout(**inputs(CLASSIFIER)),[1,2])
        self.assertEqual(output['planned_class_name'],'neu')
        self.assertIsNone(output['prepared_frame_index']);self.assertIsNone(output['prepared_frame_time_s'])
        self.assertEqual(output['temporal_scope'],'whole_prepared_clip')
        self.assertFalse(output['scope']['actual_parent_classes_verified'])

    def test_invalid_masks_times_shapes_and_scope_refused(self):
        variants=[]
        for field,value in [('input_kind','frame_features'),('input_kind','diagnostic_preview'),('hook_name','temporal'),
            ('hook_shape',[4,196,768]),('hook_shape',[4,197,767]),('sample_ids',['same','same']),
            ('frame_mask',[[1,False,True,False],[False,True,False,True]]),
            ('frame_mask',[[False]*4,[False,True,False,True]]),
            ('frame_times_s',[[.3,0.,.2,0.],[0.,.1,0.,.9]]),
            ('frame_times_s',[[.2,math.nan,.2,0.],[0.,.1,0.,.9]]),
            ('prepared_duration_s',[.1,1.])]:
            variant=inputs();variant[field]=value;variants.append((field,value,variant))
        for field,value,variant in variants:
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):build_visual_v0_token_layout(**variant)

    def test_finite_budget_and_hook_index_type_bounds(self):
        variant=inputs();variant['frame_mask']=[r*9 for r in variant['frame_mask']]
        with self.assertRaises(ValueError):build_visual_v0_token_layout(**variant)
        layout=build_visual_v0_token_layout(**inputs())
        for bad in ([4,0,0],[0,197,0],[0,1,768],[False,1,0],[0,1],[0,-1,0]):
            with self.subTest(indices=bad),self.assertRaises(ValueError):locate_visual_v0_hook_element(layout,bad)

    def test_serialized_layout_tampering_or_provenance_upgrade_refused(self):
        original=build_visual_v0_token_layout(**inputs())
        for mutate in (lambda x:x['flattened_valid_frames'][0].update(prepared_frame_index=1),
            lambda x:x['scope'].update(real_parent_bound=True),lambda x:x.update(extra_parent_verified=True)):
            changed=copy.deepcopy(original);mutate(changed)
            with self.assertRaises(ValueError):locate_visual_v0_hook_element(changed,[0,1,0])
        self.assertTrue(original['scope']['metadata_geometry_only'])

if __name__=='__main__':unittest.main()
