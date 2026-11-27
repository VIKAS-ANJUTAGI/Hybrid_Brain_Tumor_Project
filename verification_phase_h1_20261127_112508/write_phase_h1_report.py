import json
from pathlib import Path
root=Path(__file__).resolve().parent
api=json.loads((root/'live_api_snapshot.json').read_text(encoding='utf-8-sig'))
q=json.loads((root/'qiskit_prediction.json').read_text(encoding='utf-8-sig'))
models=[]
for key in ['logistic_regression','random_forest','vqc_2','vqc_4','vqc_8']:
 x=json.loads((root/f'live_{key}.json').read_text(encoding='utf-8-sig'))
 models.append({'id':key,'engine':x['prediction_source']['engine'],'kind':x['prediction_source']['kind'],'slice_count':x['slice_count'],'positive_slices':x['positive_slices'],'negative_slices':x['negative_slices'],'slice0_probability':x['detections'][0]['probability'],'segmentation_status':x['segmentation_status']})
models.append({'id':'qiskit_vqc_16','engine':q['prediction_source']['engine'],'kind':q['prediction_source']['kind'],'artifact':q['prediction_source']['artifact'],'slice_count':q['slice_count'],'positive_slices':q['positive_slices'],'negative_slices':q['negative_slices'],'slice0_probability':q['detections'][0]['probability'],'slice79_probability':q['detections'][79]['probability'],'segmentation_status':q['segmentation_status']})
report={
 'phase':'H.1 final verification environment recovery',
 'python_environments':[
  {'purpose':'Regression tests','executable':r'C:\Users\Vikas Anjutagi\AppData\Local\Programs\Python\Python311\python.exe','python':'3.11','pytest':'9.0.2','status':'VERIFIED'},
  {'purpose':'Qiskit tests and live backend','executable':r'C:\Users\Vikas Anjutagi\AppData\Local\Temp\hybrid-brain-tumor-qiskit-core-verification\Scripts\python.exe','python':'3.11','pytest':'9.0.2','qiskit':'2.6.1','qiskit-aer':'0.18.4','qiskit-machine-learning':'0.9.1','numpy':'2.4.4','pandas':'3.0.2','scikit-learn':'1.9.1','torch':'2.11.0','pennylane':'0.45.1','status':'VERIFIED'},
  {'purpose':'Browser automation','executable':r'C:\Users\Vikas Anjutagi\AppData\Local\Temp\hybrid-brain-tumor-playwright-verification\Scripts\python.exe','python':'3.11','playwright':'1.65.2','browser':r'C:\Program Files\Google\Chrome\Application\chrome.exe','status':'VERIFIED'}
 ],
 'tests':[
  {'suite':'Qiskit','status':'FAILED','passed':12,'failed':1,'failed_test':'test_qiskit_training.py::test_training_update_gradients_serialization_and_prediction_interface','cause':'QiskitVQC16.load rejects the test model configured with batch_size=1 because the artifact validator requires the frozen candidate batch_size=16.'},
  {'suite':'Hybrid pipeline','status':'VERIFIED','passed':14,'subtests_passed':5},
  {'suite':'Dashboard','status':'VERIFIED','passed':12},
  {'suite':'Classical models','status':'VERIFIED','passed':2},
  {'suite':'Segmentation','status':'VERIFIED','passed':19},
  {'suite':'Data loading, dataset building, normalization, slice features','status':'VERIFIED','passed':36,'subtests_passed':12},
  {'suite':'PennyLane/quantum regressions','status':'VERIFIED','passed':44,'subtests_passed':30}
 ],
 'live_api':{
  'backend_startup':'VERIFIED','health':api['health'],'models':api['models']['models'],'patients':api['patients'],
  'detector_predictions':models,
  'other_dashboard_endpoints':{'/api/comparison':200,'/api/final-test-results':200,'/api/segmentation-metrics':200}
 },
 'frozen_artifacts':{
  'status':'VERIFIED','source':'Phase F.2 frozen Qiskit model and paired reducer',
  'model_sha256':'4e2d51632eae4402c0b3686cdb936dbede162c8e60617737213b3a8a3788408e',
  'reducer_sha256':'5dc1ff28244d7e0ee7596c0c1e4ebebc5a425137dcc5bc8ee6674c9180cb7169'
 },
 'mri_visualization':{
  'status':'VERIFIED','original_and_enhanced_pngs_distinct':True,'enhancement':'CLAHE applied to a normalized uint8 display buffer; original volume is read-only in this path',
  'ground_truth_rendering':'VERIFIED','patient_and_slice_alignment':'VERIFIED','patient_selection':'VERIFIED','slice_navigation':'VERIFIED'
 },
 'no_tumor_slice_example':{
  'status':'VERIFIED','api_patient_id':'BraTS-GLI-00003-000','zero_based_slice_index':0,'ground_truth_pixels':0,
  'complete_patient_mask_pixels':99239,'dashboard_label':'No-Tumor Slice Example','separate_no_tumor_dataset':'NOT VERIFIED; none found under data/ (separate dataset is not required for this feature)'
 },
 'browser':{
  'status':'FAILED','browser':'Chrome installed at C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe','desktop_viewport':{'width':1440,'height':1000},
  'mobile_viewport':{'width':390,'height':844,'effective_width':390,'effective_height':844,'document_width':394,'horizontal_overflow_px':4},
  'browser_console_errors':0,
  'screenshots':{
   'main_dashboard':'screenshots/01_main_dashboard_desktop.png',
   'original_vs_enhanced_mri':'screenshots/02_original_vs_enhanced_mri.png',
   'qiskit_selection_and_metrics':'screenshots/03_qiskit_vqc16_selection_and_metrics.png',
   'actual_detection_prediction':'screenshots/04_actual_detection_prediction.png',
   'unet_segmentation_with_nonempty_ground_truth':'screenshots/09_unet_gt_positive_slice79.png',
   'no_tumor_slice_example':'screenshots/08_no_tumor_slice_example_initial.png',
   'mobile_dashboard':'screenshots/10_mobile_dashboard_390x844.png'
  }
 },
 'remaining_defects':['Qiskit serialization test fails for a non-frozen batch_size=1 model.','At 390x844 CSS viewport, dashboard content is 394px wide, causing 4px horizontal overflow.'],
 'source_files_modified_by_verification':[],
 'verification_output_directory':str(root)
}
(root/'phase_h1_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(root/'phase_h1_report.json')
