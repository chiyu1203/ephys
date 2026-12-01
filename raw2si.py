import time, os, json, warnings,sys
import probeinterface as pi
from probeinterface import read_prb, Probe
from probeinterface.plotting import plot_probe
import spikeinterface.core as si
import spikeinterface.extractors as se
import spikeinterface.preprocessing as spre
#import spikeinterface.postprocessing as spost
import spikeinterface.sorters as ss
#import spikeinterface.qualitymetrics as sq
#import spikeinterface.exporters as sep
from estimate_drift_motion import AP_band_drift_estimation, LFP_band_drift_estimation
from spikeinterface.sortingcomponents.motion import (
    correct_motion_on_peaks,
    interpolate_motion,
    estimate_motion,
)
import spikeinterface.widgets as sw
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import numcodecs
warnings.simplefilter("ignore")
#import spikeinterface.curation as scur
n_cpus = os.cpu_count()
n_jobs = n_cpus - 4

global_job_kwargs = dict(n_jobs=n_jobs, chunk_duration="5s", progress_bar=False)
si.set_global_job_kwargs(**global_job_kwargs)
current_working_directory = Path.cwd()
parent_dir = current_working_directory.resolve().parents[0]
if sys.platform =="darwin":
    utilities_string="/utilities"
else:
    utilities_string="\\utilities"
sys.path.insert(
    0, str(parent_dir) + utilities_string
)  ## 0 means search for new dir first and 1 means search for sys.path first
from useful_tools import find_file

"""
This pipeline uses spikeinterface as a backbone. This file includes preprocessing and sorting, converting raw data from openEphys to putative spikes by various sorters
"""
def save_event_timing(oe_folder):
    event = se.read_openephys_event(oe_folder)
    evts=event.get_events(channel_id=event.channel_ids[0])
    pd_data=evts[evts['label']=='1']
    camera_data=evts[evts['label']=='2']
    barcode_data=evts[evts['label']=='3']
    if pd_data.shape[0]>1:
        pd_on=pd_data['time']
        pd_off=pd_data['time']+pd_data['duration']
        np.save(oe_folder/"pd.npy",np.vstack((pd_on,pd_off)))
    if camera_data.shape[0]>1:
        np.save(oe_folder/"camera_pulse.npy",camera_data['time'])
    if barcode_data.shape[0]>1:
        barcode_on=barcode_data['time']
        barcode_off=barcode_data['time']+barcode_data['duration']
        np.save(oe_folder/"barcode.npy",np.vstack((barcode_on,barcode_off)))
    

def generate_sorter_suffix(this_sorter):
    if this_sorter.lower() in ["spykingcircus2","sc2"]:
        sorter_suffix = "_SC2"
    elif this_sorter.lower() in ["tridesclous2","tc2"]:
        sorter_suffix = "_TC2"
    elif this_sorter.lower() in ["mountainsort5","ms5"]:
        sorter_suffix = "_MS5"
    elif this_sorter.lower() in ["herdingspikes","hs2"]:
        sorter_suffix = "_HS2"
    elif this_sorter.lower() in ["kilosort3","ks3"]:
        sorter_suffix = "_KS3"
    elif this_sorter.lower() in ["kilosort4","ks4"]:
        sorter_suffix = "_KS4"
    else:
        print("sorter not identified. No suffix will be added")
    return sorter_suffix
def motion_correction_shankbyshank(recording_saved,oe_folder,analysis_methods):
    motion_corrector=analysis_methods.get("motion_corrector")
    probe_type = analysis_methods.get("probe_type")
    if probe_type=="H5_stacked":
        probe_ymax_ymin=[-100,600]
    else:
        probe_ymax_ymin=[-100,400]
    if probe_type=="P2":
        (win_step_um,win_scale_um)=(30,100)
    else:
        (win_step_um,win_scale_um)=(75,150)
    recording_corrected_dict = {}
    #create a temporary boolean here to account for correct motion not ready to accept dict. If the recording is an Object, it wwill first split it based groups. If an recording Object has no the group attribute,
    #that means it does not go through this line raw_rec = raw_rec.set_probe(probe,group_mode='by_shank') to create the attribute. In this case, a fake Group0 is created just because the function needs that
    #After correcting motion, a dictionary will be created, which can be used in the following analysis
    if type(recording_saved) == dict:
        for group, sub_recording in recording_saved.items():
            print(f"this probe has number of channels to analyse: {len(sub_recording.ids_to_indices())}")
            recording_corrected,motion_info_list=AP_band_drift_estimation(group,sub_recording,oe_folder,analysis_methods,win_step_um,win_scale_um)
            recording_corrected_dict[group]=recording_corrected
    elif len(np.unique(recording_saved.get_property('group')))>1:
        recording_saved = recording_saved.split_by(property='group', outputs='dict')
        for group, sub_recording in recording_saved.items():
            print(f"this probe has number of channels to analyse: {len(sub_recording.ids_to_indices())}")
            recording_corrected,_=AP_band_drift_estimation(group,sub_recording,oe_folder,analysis_methods,win_step_um,win_scale_um)
            recording_corrected_dict[group]=recording_corrected
    else:
        group=0
        recording_corrected,motion_info_list=AP_band_drift_estimation(group,recording_saved,oe_folder,analysis_methods,win_step_um,win_scale_um)
        recording_corrected_dict[group]=recording_corrected
        test_folder = oe_folder /f'motion_shank{group}'/motion_corrector
        if motion_corrector!='testing' and analysis_methods.get("skip_motion_correction")==False:
            motion_info=motion_info_list[0]
            motion = motion_info["motion"]
            fig, (ax1,ax2) = plt.subplots(ncols=2, figsize=(12, 8), sharey=True)
            sw.plot_probe_map(recording_saved, ax=ax1)
            peaks = motion_info["peaks"]
            sr = recording_saved.get_sampling_frequency()
            time_lim0 = 0.0
            time_lim1 = 500.0
            mask = (peaks["sample_index"] > int(sr * time_lim0)) & (peaks["sample_index"] < int(sr * time_lim1))
            sl = slice(None, None, 5)
            amps = np.abs(peaks["amplitude"][mask][sl])
            amps /= np.quantile(amps, 0.95)
            c = plt.get_cmap("inferno")(amps)
            color_kargs = dict(alpha=0.2, s=2, c=c)
            peak_locations = motion_info["peak_locations"]
            ax1.scatter(peak_locations["x"][mask][sl], peak_locations["y"][mask][sl], **color_kargs)
            ax1.set_ylim(probe_ymax_ymin[0], probe_ymax_ymin[1])
            ax1.set_title('detected peak location')
            peak_locations2 = correct_motion_on_peaks(peaks, peak_locations, motion,recording_saved)
            sw.plot_probe_map(recording_saved, ax=ax2)
            ax2.scatter(peak_locations2["x"][mask][sl], peak_locations2["y"][mask][sl], **color_kargs)
            ax2.set_ylim(probe_ymax_ymin[0], probe_ymax_ymin[1])
            ax2.set_title('corrected peak location')
            peak_location_figure=test_folder/"corrected_peak_location.png"
            if peak_location_figure.exists() and analysis_methods.get("overwrite_curated_dataset")==False:
                print("the figure exists. analysis methods that does not overwrite it is chosen")
            else:
                fig.savefig(peak_location_figure)
    return recording_corrected_dict

def get_preprocessed_recording(oe_folder,analysis_methods):

    if (
        analysis_methods.get("load_prepocessed_file") == True
        and (oe_folder / "preprocessed_compressed.zarr").is_dir()
    ):
        recording_saved = si.read_zarr(oe_folder / "preprocessed_compressed.zarr")
        print('load preprocessed compresssed file')
        fs = recording_saved.get_sampling_frequency()
    elif (
        analysis_methods.get("load_prepocessed_file") == True
        and (oe_folder / "preprocessed").is_dir()
    ):
        print(
            "Looks like you do not have compressed files. Read the original instead"
        )
        recording_saved = si.load_extractor(oe_folder / "preprocessed")
        fs = recording_saved.get_sampling_frequency()
    else:
        print("Load meta information from openEphys")
        tmin_tmax = analysis_methods.get("tmin_tmax")
        this_experimenter = analysis_methods.get("experimenter")
        probe_type = analysis_methods.get("probe_type")
        plot_traces = analysis_methods.get("plot_traces")
        #raw_rec = se.read_openephys(oe_folder,stream_id='0')
        raw_rec = se.read_openephys(oe_folder,block_index=0,stream_id='0')
        save_event_timing(oe_folder)
        fs = raw_rec.get_sampling_frequency()
        if analysis_methods.get("load_raw_traces") == True:
            trace_snippet = raw_rec.get_traces(
                start_frame=int(fs * 0), end_frame=int(fs * 2)
            )
        # Slice the recording if needed
        if tmin_tmax[1]>0 and tmin_tmax[1]>tmin_tmax[0]:
            start_sec = tmin_tmax[0]
            end_sec = tmin_tmax[1]
            rec_of_interest = raw_rec.frame_slice(start_frame=start_sec * fs, end_frame=end_sec * fs)
        elif tmin_tmax[1]<0:
            print("tmax <0 means to analyse the entire recording")
        else:
            ValueError("tmax needs to be bigger than tmin to select certain section of the recording")

        ################load probe information################
        if probe_type in ["H10_stacked","H10_rev","H10_32ch","P2","H6D","H6D_2132","H5_stacked"]:
            if probe_type == "H10_stacked":
                probe_map_file_name="H10_stacked_probes_2D.json"
                probe = stacked_probes.probes[0]
            elif probe_type == "H10_rev":
                probe_map_file_name="H10_RHD2164_rev_openEphys_mapping.json"
                probe_name= "ASSY-77-H10"
            elif probe_type == "H10_32ch":
                probe_map_file_name="H10_RHD2164_32channels.prb"
                probe_name= "ASSY-77-H10"
                #stacked_probes = pi.read_prb("H10_RHD2164_32channels.prb")
                #stacked_probes = pi.read_probeinterface("H10_RHD2164_32channels.json")
                #did not use this function because the error is yet fix in the json file. ValueError: The given Probe either has 'device_channel_indices' that does not match channel count
            elif probe_type == "P2":
                probe_map_file_name="P2_RHD2132_openEphys_mapping.json"
                probe_name= "ASSY-37-P-2"
            elif probe_type == "H6D":
                #probe_map_file_name="H6D_RHD2164_openEphys_mapping.prb"
                probe_map_file_name="H6D_RHD2164_openEphys_mapping.json"
                probe_name= "ASSY-77-H6D"
            elif probe_type == "H6D_2132":
                probe_map_file_name="H6D_2_RHD2132_openEphys_mapping.json"
                probe_name= "ASSY-77-H6D"
            elif probe_type == "H5_stacked":
                probe_map_file_name="H5_stacked_probes_2D.prb"
                probe_name= "ASSY-77-H5"

            if probe_map_file_name.endswith('prb'):
                stacked_probes =  pi.read_prb(probe_map_file_name)
                for i in range(len(stacked_probes.probes)):
                    stacked_probes.probes[i].set_shank_ids([f"{i}"]*stacked_probes.probes[i].get_contact_count())
            else:
                stacked_probes = pi.read_probeinterface(probe_map_file_name)
                probe_data = stacked_probes.probes[0]
            # added probe information but drop AUX channels here
            #raw_rec = raw_rec.set_probegroup(stacked_probes,group_mode='by_shank')
            raw_rec.set_probegroup(stacked_probes,group_mode='by_shank')
        else:              
            manufacturer = "cambridgeneurotech"
            if probe_type == "H5":
                probe_name = "ASSY-77-H5"
                connector_type="ASSY-77>Adpt.A64-Om32_2x-sm-cambridgeneurotech>RHD2164"
            elif probe_type == "H10":
                probe_name = "ASSY-77-H10"
                connector_type="ASSY-77>Adpt.A64-Om32_2x-sm-cambridgeneurotech>RHD2164"
            else:
                print("the name of probe not identified. stop the programme")
                return
            probe_data = pi.get_probe(manufacturer, probe_name)
            probe_data.to_dataframe(complete=True).loc[
                :, ["contact_ids", "shank_ids", "device_channel_indices"]
            ]
            probe_data.wiring_to_device(connector_type)
            probe_map_file_name='XXX.json'
            # added probe information but drop AUX channels here
            #
            raw_rec.set_probe(probe_data,group_mode='by_shank')
                    
        raw_rec.annotate(
            description=f"Dataset of {this_experimenter}"
        )  # should change here for something related in the future
        ################ estimate motion with LFP band ################
        #As we do not analyse LFP data, there was no need to correct motion based on LFP band. However, this estimation can be good to validate the result from spike-band based motion estimation
        # https://spikeinterface.readthedocs.io/en/latest/how_to/drift_with_lfp.html
        lfp_drift_estimation=False
        if lfp_drift_estimation:
            raw_rec_dict = raw_rec.split_by(property='group', outputs='dict')
            for group, rec_per_shank in raw_rec_dict.items():
                if probe_type in ["H10_rev", "H10"] and group==1:
                    print("this probe has a broken shank")
                    continue
                motion_lfp=LFP_band_drift_estimation(group,rec_per_shank,oe_folder)
        elif plot_traces:
            raw_rec_dict = raw_rec.split_by(property='group', outputs='dict')
            fig0=plt.figure(figsize=[64,48])
            for group, rec_per_shank in raw_rec_dict.items():
                figcode=int(f"22{group+1}")
                ax=fig0.add_subplot(figcode)
                sw.plot_traces(rec_per_shank,  mode="auto",ax=ax)
            fig0.savefig(oe_folder /'before_band_pass_and_remove_channels.png')
        ################ preprocessing ################
        # apply band pass filter
        ### need to double check whether there is a need to convert data type to float32. It seems that this will increase the size of the data
        recording_f = spre.bandpass_filter(raw_rec, freq_min=600, freq_max=6000)
        #recording_f = spre.bandpass_filter(raw_rec, freq_min=600, freq_max=6000,filter_order=2,ftype="bessel") ## in the hands-on tutorial, one speaker use bessel filter
        #recording_f = spre.bandpass_filter(raw_rec, freq_min=600, freq_max=6000,dtype="float32")# it sounds that people recommend to run two separate bandpass filter for motion estimation and for spike sorting.
        # recording_f = spre.highpass_filter(raw_rec, freq_min=300,dtype="float32")
        

        if analysis_methods.get("remove_dead_channels")==True:
            """
            This step should be done before saving preprocessed files because ideally the preprocessed file we want to create is something ready for spiking
            detection, which means neural traces gone through bandpass filter and common reference.
            However, applying common reference takes signals from channels of interest which requires us to decide what we want to do with other bad or noisy channels first.
            """
            if probe_type == "H10_rev":
                broken_shank_ids=np.array(['CH33','CH34','CH35','CH36','CH37','CH38','CH39','CH40','CH41','CH42','CH43','CH44','CH45','CH46','CH47','CH48','CH49','CH50','CH51','CH52','CH53','CH54','CH55','CH56','CH57','CH58','CH59','CH60','CH61','CH62','CH63','CH64'])
                recording_f = recording_f.remove_channels(
                        broken_shank_ids
                    )
            elif probe_type == "H10":
                broken_shank_ids=np.array(['CH1','CH2','CH3','CH4','CH5','CH6','CH7','CH8','CH9','CH10','CH11','CH12','CH13','CH14','CH15','CH16','CH17','CH18','CH19','CH20','CH21','CH22','CH23','CH24','CH25','CH26','CH27','CH28','CH29','CH30','CH31','CH32'])
                recording_f = recording_f.remove_channels(
                        broken_shank_ids
                    )
            elif probe_type == "H5_stacked":
                broken_shank_ids=np.array(['CH35','CH59','CH37','CH57','CH39','CH55','CH41','CH52','CH43','CH54','CH45','CH48','CH47','CH64','CH50','CH62','CH82','CH110','CH83','CH109','CH84','CH108','CH85','CH103','CH86','CH102','CH87','CH89','CH88','CH97','CH104','CH98'])
                recording_f = recording_f.remove_channels(
                        broken_shank_ids
                    )
            bad_channel_ids,channel_labels = spre.detect_bad_channels(recording_f)
            (dead_inds,) = np.where(channel_labels=='dead')
            dead_channel_ids = recording_f.channel_ids[dead_inds]
            log_name='si_channels_quality.txt'
            f=open(oe_folder/log_name,"w")
            print(f"bad_channel_ids are {bad_channel_ids}. Here are the labels {channel_labels}",file=f)
            f.close()
            if analysis_methods.get("analyse_good_channels_only") == True:
                recording_f = recording_f.remove_channels(
                    bad_channel_ids
                )  #try this functino interpolate_bad_channels when I can put 3 shanks in the brain plus when there is some noisy channels
                #https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.preprocessing.interpolate_bad_channels
            elif analysis_methods.get("interpolate_noisy_channels")==True:
                ##this function is still buggy so just treat this option as keeping noisy channels while removing dead channels
                recording_f = recording_f.remove_channels(dead_channel_ids)
                #recording_f=spre.interpolate_bad_channels(dead_channel_ids)
            else: 
                pass
        ##start to split the recording into groups here because remove bad channels function is not ready to receive dict as input
        recordings_dict = recording_f.split_by(property='group', outputs='dict')

        fig0=plt.figure(figsize=[64,48])
        for group, rec_per_shank in recordings_dict.items():
            figcode=int(f"22{group+1}")
            ax=fig0.add_subplot(figcode)
            sw.plot_traces(rec_per_shank,  mode="auto",ax=ax)
        fig0.savefig(oe_folder /'after_band_pass_and_remove_channels.png')
        # apply common median reference to remove common noise
        recording_cmr = spre.common_reference(
            recordings_dict, reference="global", operator="median"
        )
        '''
        ref_channel_idslist | str | int | None, default: None
If “global” reference, a list of channels to be used as reference. If “single” reference, a list of one channel or a single channel id is expected. If “groups” is provided, then a list of channels to be applied to each group is expected.
        '''
        fig_cmr=plt.figure(figsize=[64,48])
        for group, rec_per_shank in recording_cmr.items():
            figcode=int(f"12{group+1}")
            ax=fig_cmr.add_subplot(figcode)
            sw.plot_traces(rec_per_shank,  mode="auto",ax=ax)
        fig_cmr.savefig(oe_folder /'after_cmr.png')

        # another filter to consider: https://github.com/SpikeInterface/SpikeInterface-Training-Edinburgh-May24/blob/main/hands_on/preprocessing/preprocessing.ipynb
        # recording_cmr = spre.highpass_spatial_filter(
        #     recording_f
        #)
    if "recording_cmr" in locals():
        rec_of_interest = recording_cmr
    else:
        rec_of_interest = recording_saved
        rec_of_interest.annotate(
            is_filtered=True
        )  # needed to add this somehow because when loading a preprocessed data saved in the past, that data would not be labeled as filtered data
    return rec_of_interest


def raw2si(thisDir, json_file):
    oe_folder = Path(thisDir)
    if isinstance(json_file, dict):
        analysis_methods = json_file
    else:
        with open(json_file, "r") as f:
            print(f"load analysis methods from file {json_file}")
            analysis_methods = json.loads(f.read())
    this_sorter = analysis_methods.get("sorter_name")
    motion_corrector = analysis_methods.get("motion_corrector")
    plot_traces = analysis_methods.get("plot_traces")
    probe_type = analysis_methods.get("probe_type")
    sorter_suffix = generate_sorter_suffix(this_sorter)
    result_folder_name = "results" + sorter_suffix
    sorting_folder_name = "sorting" + sorter_suffix
    
    load_previous_methods=analysis_methods.get("load_previous_methods",False)
    if load_previous_methods:
        previous_methods_file=find_file(oe_folder / sorting_folder_name, "analysis_methods_dictionary_backup.json")
        if previous_methods_file!=None:
            with open(previous_methods_file, "r") as f:
                print(f"load analysis methods from previous file {previous_methods_file}")
                previous_analysis_methods = json.loads(f.read())
            analysis_methods.update(previous_analysis_methods)
        else:
            print("previous analysis methods file is not found. Use the current one.")

    
    if (oe_folder / sorting_folder_name).is_dir() and analysis_methods.get("overwrite_curated_dataset") == False:
        sorting_spikes = si.load_extractor(oe_folder / sorting_folder_name)
        w_rs = sw.plot_rasters(sorting_spikes, time_range=(0, 30), backend="matplotlib")
        return print("this data is processed already.")
    else:
        rec_of_interest=get_preprocessed_recording(oe_folder,analysis_methods)
        # at the moment, leaving raw data intact while saving preprocessed files in compressed format but in the future,
        # we might want to remove the raw data to save space
        # more information about this idea can be found here https://github.com/SpikeInterface/spikeinterface/issues/2996#issuecomment-2486394230
        compressor_name = "zstd"
        if analysis_methods.get("save_prepocessed_file") == True:
            if (oe_folder / "preprocessed_compressed.zarr").is_dir():
                if analysis_methods.get("overwrite_curated_dataset") == True:
                    compressor = numcodecs.Blosc(
                        cname=compressor_name, clevel=9, shuffle=numcodecs.Blosc.BITSHUFFLE
                    )
                    if type(rec_of_interest) == dict:#create a temporary boolean here to account for that save.() function can not take dict as input
                        rec_of_interest=si.aggregate_channels(rec_of_interest)
                    recording_saved = rec_of_interest.save(
                        format="zarr",
                        folder=oe_folder / "preprocessed_compressed.zarr",
                        compressor=compressor,
                        overwrite=True,
                    )
                    print(f"Overwrite existing file with compressor: {compressor_name}")
                else:
                    recording_saved = rec_of_interest
                    print(
                        "Skip saving this Recording object and converting it to a binary file. Please make sure your sorters are happy with that"
                    )
            else:
                compressor = numcodecs.Blosc(
                    cname=compressor_name, clevel=9, shuffle=numcodecs.Blosc.BITSHUFFLE
                )
                if type(rec_of_interest) == dict:#create a temporary boolean here to account for that save.() function can not take dict as input
                    rec_of_interest=si.aggregate_channels(rec_of_interest)
                recording_saved = rec_of_interest.save(
                    format="zarr",
                    folder=oe_folder / "preprocessed_compressed.zarr",
                    compressor=compressor,
                )
                print(
                    f"First time to save this file. Testing compressor: {compressor_name}"
                )
        else:
            recording_saved = rec_of_interest
            print(
                "Skip saving this Recording object and converting it to a binary file. Please make sure your sorters are happy with that"
            )

        ############################# correcting drift/motion ##########################
        # There are multiple ways to correct motion artifact. We can either use kilosort's motion correction or other methods like dredge.
        # kilosort's motion correction is part of its own preprocessing step after removing common noise with common median reference (CMR) or average reference (CAR).
        # Therefore, there are drift correction and whitening steps if kilosort or kilosort's motion correction is not used.
        # Motion correction method Dredge seems do well with shorter probe https://www.youtube.com/watch?v=RYKHoipT-2A
        # Note: if we use kilosort without using its own preprocessing steps, remember to turn off those steps when calling the function.
        # For more information, please refer to https://github.com/SpikeInterface/spikeinterface/issues/3483
        
        # use manual splitting for motion for now because correct_motion function does not take dict as input yet
        #the first two parameters to test in motion correction: "win_step_um" and "win_scale_um"
        recording_saved=spre.astype(recording_saved,np.float32)
        #setting motion_corrector to 'kilosort_default' will skip motion_correction_shankbyshank
        recording_corrected_dict=motion_correction_shankbyshank(recording_saved,oe_folder,analysis_methods)

        if motion_corrector =='testing':
            return print("drift/correction testing is finished")
        if motion_corrector =='kilosort_default':
            #setting motion_corrector to 'kilosort_default' will skip whitening step here
            if type(recording_saved)==dict:
                rec_for_sorting=si.aggregate_channels(recording_saved)
            else:
                rec_for_sorting = recording_saved
            print("use the default motion correction and whitening method in the kilosort")
            pass
        else:
        ############################# whitening ##########################
            # create a temporary option here to account for manual splitting during motion correction
            if len(recording_corrected_dict)>1:
                recording_corrected=recording_corrected_dict
            else:
                recording_corrected=recording_corrected_dict[0]
            # fig_w=plt.figure(figsize=[32,16])
            # r_range=[25,50,100,150]
            # #r_range=[75,200,250,300]
            # fs = recording_corrected.get_sampling_frequency()
            # for i in range(len(r_range)+2):
            #     ax=fig_w.add_subplot(2, 6, i+1)
            #     if i==5:
            #         rec_w=recording_corrected
            #         ax.title.set_text(f'before whitening')
            #     elif i==4:
            #         rec_w = spre.whiten(recording=recording_corrected,int_scale=200,dtype=float)
            #         ax.title.set_text(f'global mode')
            #     else:
            #         this_r=r_range[i]
            #         rec_w = spre.whiten(recording=recording_corrected,mode="local",radius_um=this_r,int_scale=200,dtype=float)
            #         ax.title.set_text(f'local mode, r={this_r}um')

            #     trace_snippet = rec_w.get_traces(
            #         start_frame=int(fs * 500), end_frame=int(fs * 500.1)
            #     )
            #     n=trace_snippet.shape[0]
            #     D_demean = trace_snippet - np.mean(trace_snippet, axis=0)
            #     S = D_demean.T@D_demean * (1/n)  # TODO: check
            #     sw.plot_traces(rec_w,channel_ids=recording_corrected.channel_ids[:32],time_range=[500, 500.1],mode="auto",ax=ax,add_legend=False)
            #     ax=fig_w.add_subplot(2, 6, i+7)
            #     img=ax.imshow(S, cmap="Reds")
            #     plt.colorbar(img,ax=ax)
            # fig_w.savefig(oe_folder /f'whitening_radius_{r_range[0]}_{r_range[1]}.png')
            # rec_for_sorting = recording_corrected
            
            rec_for_sorting = spre.whiten(
                recording=recording_corrected,
                mode="local",
                radius_um=150,
                #int_scale=200,#this can be added to replicate kilosort behaviour
            )
            print("whitening is done")
            #sw.plot_traces({f"r100":rec_r100_s200},  mode="auto",time_range=[10, 10.1], backend="ipywidgets")
        ############################# spike sorting ##########################
        #print(f'theses sorters are installed in this PC {ss.installed_sorters()}')
        print(f"run spike sorting with {this_sorter}")
        sorter_params = ss.get_default_sorter_params(this_sorter)
        #print(ss.get_sorter_params_description(this_sorter))
        print(f"the default parameters are: {sorter_params}")
        if this_sorter.startswith("kilosort"):
            #update parameters based on motion correction method
            if motion_corrector =='kilosort_default':
                if probe_type=='H5' or probe_type=='H6D':
                    sorter_params.update({"nblocks": 1})
                else:
                    sorter_params.update({"nblocks": 0})
                pass
            else:
                if this_sorter == "kilosort3":
                    sorter_params.update({"skip_kilosort_preprocessing": True,"car": False,"do_correction":False})
                else:
                    #sorter_params.update({"skip_kilosort_preprocessing": True,"nblocks": 0})
                    sorter_params.update({"skip_kilosort_preprocessing": True,"do_CAR": False,"do_correction":False,"nblocks": 0})
            #update parameters based on the version of kilosort and probe types
            if this_sorter == "kilosort3":
                ## this will limit the analysis to one PC, try to use kilosort3 with Container in the future.
                kilosort_3_path = r"C:\Users\neuroPC\Documents\GitHub\Kilosort-3.0.2"
                ss.Kilosort3Sorter.set_kilosort3_path(kilosort_3_path)
            else:
                print("use kilosort4")  
                if probe_type.startswith('H10') :
                    #sorter_params.update({"dminx": 18.5,"batch_size": 60000,"nearest_templates": 16})#change the batch size here due to an error according to  https://github.com/MouseLand/Kilosort/issues/719 The error probably comes from after removing some channels manually
                    sorter_params.update({"dminx": 18.5,"batch_size": 180000,"nearest_templates": 32})
                elif probe_type=='P2':
                    sorter_params.update({"dminx": 22.5,"batch_size": 180000,"nearest_templates": 16})
                elif probe_type=='H5' or probe_type=='H6D':
                    sorter_params.update({"dminx": 22.5,"batch_size": 180000})

            if len(recording_corrected_dict)>1:
                rec_for_sorting=si.aggregate_channels(rec_for_sorting)
                sorting_spikes = ss.run_sorter_by_property(
                sorter_name=this_sorter,
                recording=rec_for_sorting,
                remove_existing_folder=True,
                grouping_property='group',
                folder=oe_folder / result_folder_name,
                verbose=True,
                **sorter_params
                )
                #engine="joblib",engine_kwargs={"n_jobs": 4}) using this may speed up the analysis
            else:
                sorting_spikes = ss.run_sorter(
                    sorter_name=this_sorter,
                    recording=rec_for_sorting,
                    remove_existing_folder=True,
                    folder=oe_folder / result_folder_name,
                    verbose=True,
                    **sorter_params,
                )
        else:
            ### add some lines here to update the parameters based on the sorter type
            #e.g. sorter_params.update({"projection_threshold": [9, 9]})
            if this_sorter.lower() in ["spykingcircus2","sc2"]:
                sorter_params.update({"apply_motion_correction": False,"apply_preprocessing": False})
                #sorter_params['general'].update({"radius_um":150})
                sorter_params['cache_preprocessing'].update({"mode": "no-cache"})
            elif this_sorter.lower() in ["tridesclous2","tc2"]:
                sorter_params.update({"apply_motion_correction": False,"apply_preprocessing": False})

            if len(recording_corrected_dict)>1:#it sounds like skipping motion correction will lead here with only one dict. Note: correct motion correction will remove channels
                rec_for_sorting=si.aggregate_channels(rec_for_sorting)
                sorting_spikes = ss.run_sorter_by_property(
                sorter_name=this_sorter,
                recording=rec_for_sorting,
                remove_existing_folder=True,
                grouping_property='group',
                folder=oe_folder / result_folder_name,
                **sorter_params
                )
            else:
                sorting_spikes = ss.run_sorter(
                    sorter_name=this_sorter,
                    recording=rec_for_sorting,
                    remove_existing_folder=True,
                    folder=oe_folder / result_folder_name,
                    **sorter_params
                )
        ##this will return a sorting object
    ############################# spike sorting preview and saving ##########################
        w_rs = sw.plot_rasters(sorting_spikes, time_range=(0, 30), backend="matplotlib")
        if (
            analysis_methods.get("save_sorting_file") == True
            and analysis_methods.get("overwrite_curated_dataset") == True
        ):
            sorting_spikes.save(folder=oe_folder / sorting_folder_name, overwrite=True)
            json_string = json.dumps(analysis_methods, indent=1)
            with open(oe_folder / sorting_folder_name / "analysis_methods_dictionary_backup.json", "w") as f:
                f.write(json_string)

    return print("Spiking sorting done. The rest of the tasks can be done in other PCs")


if __name__ == "__main__":
    #thisDir = r'Y:/GN25031/250803/looming/session2/2025-08-03_21-24-13'#bad_channel_ids ['CH3' 'CH5' 'CH6' 'CH7' 'CH10']
    #thisDir = r'Y:/GN25034/250907/gratings/session1/2025-09-08_00-40-55'#bad_channel_ids ['CH5' 'CH7' 'CH10']
    #thisDir = r'Y:/GN25034/250907/coherence/session1/2025-09-08_01-12-18'#bad_channel_ids ['CH24']
    #thisDir = r'Y:\GN25034\250907\gratings\session1\2025-09-08_00-40-55'#bad_channel_ids ['CH24']
    #thisDir = r'Y:\GN25038\250924\gratings\session1\2025-09-24_18-40-05'#bad_channel_ids ['CH3']
    #thisDir = r"Y:\GN25029\250729\looming\session1\2025-07-29_15-22-54"
    #thisDir = r"Y:\GN25046\251018\sweeping\session1\2025-10-18_17-57-39"
    #thisDir = r"Y:\GN25048\251019\looming\session1\2025-10-19_18-50-34"
    #thisDir = r"Y:\GN25046\251018\sweeping\session1\2025-10-18_17-57-39"
    #thisDir = r"Y:\GN25044\251012\looming\session2\2025-10-12_17-42-09"#['CH3' 'CH4' 'CH5' 'CH6' 'CH7' 'CH10' 'CH13' 'CH15' 'CH20' 'CH29' 'CH30']the last three are noisy
    #thisDir = r"Y:\GN25044\251012\sweeping\session1\2025-10-12_19-05-58"
    #thisDir = r"Y:\GN25049\251026\looming\session1\2025-10-25_16-06-08"
    #thisDir = r"Y:\GN25049\251026\looming\session3\2025-10-25_20-08-11"
    #thisDir = r"Y:\GN25049\251026\looming\session2\2025-10-25_18-23-55"
    #thisDir = r"Y:\GN25052\251102\coherence\session1\2025-11-02_21-29-57"#noisy channels= ['CH5','CH31','CH33']; bad channels=['CH20','CH61']
    #thisDir = r"Y:\GN25052\251102\sweeping\session1\2025-11-02_20-08-16"
    #thisDir = r"Y:\GN25051\251101\coherence\session1\2025-11-01_21-03-09"#noisy channels= ['CH20','CH33','CH49','CH61','CH62','CH63','CH64']bad channels= ['CH5','CH31','CH33','CH59']
    #thisDir = r"Y:\GN25051\251101\looming\session2\2025-11-01_22-39-06"
    #thisDir = r"Y:\GN25051\251101\gratings\session1\2025-11-01_20-31-41"#noisy channels= ['CH3','CH5','CH20','CH49','CH51','CH53','CH54','CH61','CH62','CH63','CH64'] bad channels= ['CH5','CH31','CH33','CH59']
    #thisDir = r"Y:\GN25051\251101\looming\session1\2025-11-01_16-35-52"
    #thisDir = r"Y:\GN25051\251101\sweeping\session1\2025-11-01_18-24-40"
    #thisDir = r"Y:\GN25052\251102\looming\session1\2025-11-02_16-06-04"
    #thisDir = r"Y:\GN25052\251102\gratings\session1\2025-11-02_17-41-06"
    #thisDir = r"Y:\GN25055\251115\looming\session1\2025-11-15_19-01-54"#noisy channels= ['CH49']
    #thisDir = r"Y:\GN25053\251108\looming\session4\2025-11-08_21-23-22"
    #thisDir = r"Y:\GN25056\251116\gratings\session2\2025-11-16_19-00-27"
    #thisDir = r"Y:\GN25057\251122\looming\session2\2025-11-22_12-39-33"
    #thisDir = r"Y:\GN25063\251213\flashing\session1\2025-12-13_16-03-57"
    #thisDir = r"Y:\GN25057\251122\looming\session2\2025-11-22_12-39-33"
    #thisDir = r"Y:\GN25049\251025\looming\session4\2025-10-25_21-53-25"
#     ['CH3' 'CH4' 'CH5' 'CH6' 'CH7' 'CH10' 'CH12' 'CH13' 'CH15' 'CH16' 'CH17'
#  'CH18' 'CH20' 'CH21' 'CH22' 'CH24' 'CH25' 'CH28' 'CH29' 'CH30' 'CH32']
# channel_labels ['good' 'good' 'noise' 'noise' 'noise' 'noise' 'noise' 'good' 'good'
#  'noise' 'good' 'noise' 'noise' 'good' 'noise' 'noise' 'dead' 'dead'
#  'good' 'dead' 'dead' 'dead' 'good' 'dead' 'dead' 'good' 'good' 'dead'
#  'dead' 'dead' 'good' 'dead']
    #thisDir = r"Y:\GN25063\251213\gratings\session1\2025-12-13_17-21-16"
#     ['CH1' 'CH3' 'CH4' 'CH5' 'CH6' 'CH7' 'CH9' 'CH10' 'CH11' 'CH12' 'CH13'
#  'CH15' 'CH16' 'CH17' 'CH18' 'CH19' 'CH20' 'CH21' 'CH22' 'CH24' 'CH25'
#  'CH28' 'CH29' 'CH30' 'CH31' 'CH32']
# channel_labels ['noise' 'good' 'noise' 'noise' 'noise' 'noise' 'noise' 'good' 'noise'
#  'noise' 'noise' 'noise' 'noise' 'good' 'noise' 'noise' 'dead' 'dead'
#  'dead' 'dead' 'dead' 'dead' 'good' 'dead' 'dead' 'good' 'good' 'dead'
#  'dead' 'dead' 'dead' 'dead']
    #thisDir = r"Y:\GN25054\251109\sweeping\session2\2025-11-09_20-11-37"
    #thisDir = r"Y:\GN25040\250928\looming\session2\2025-09-28_18-23-15"
    #thisDir = r"Y:\GN25039\250927\looming\session3\2025-09-27_18-43-31"
    #thisDir = r"Y:\GN25037\250922\looming\session2\2025-09-22_15-59-41"
    #thisDir = r"Y:\GN25060\251130\coherence\session1\2025-11-30_14-25-01"
    #thisDir = r"Y:\GN25070\251228\2025-12-28_13-34-35"
    #thisDir = r"C:\Users\neuroPC\Documents\Open Ephys\2026-01-08_16-32-46"
    #thisDir = r"Y:/GN25070/251228/looming/sessoin1/2025-12-28_13-48-28"
    #thisDir = r"C:\Users\neuroPC\Documents\Open Ephys\2026-01-18_15-25-15"
    #thisDir = r"Y:\GN26006\260118\2026-01-18_13-46-33"
    #thisDir = r"Y:\GN26005\260117\2026-01-17_15-35-48"
    #thisDir = r"Y:\GN26008\250727\spontaneous\session1\2026-01-25_14-33-17"
    #thisDir = r"Y:\GN26008\250727\spontaneous\session2\2026-01-25_20-19-40"
    #thisDir = r"Y:\GN26007\260124\spontaneous\session1\2026-01-24_17-22-09"
    #thisDir = r"Y:\GN26009\260131\sweeping\session3\2026-01-31_19-13-43"
    #thisDir = r"Y:\GN26010\260201\sweeping\session1\2026-02-01_13-37-26"
    #thisDir = r"Y:\GN26010\260201\density\session1\2026-02-01_15-32-08"
    #thisDir = r"Y:\GN26011\260207\sweeping\session3\2026-02-07_18-23-41"
    #thisDir = r"Y:\GN26022\260314\sweeping\session1\2026-03-14_15-29-04"
    thisDir = r"Y:\GN26081\260718\sweeping\session1\2026-07-18_13-24-25"
    #thisDir = r"Y:\GN26006\260118\looming\session1\2026-01-18_14-14-20"
    #thisDir = r"Y:\GN26065\260524\choices\session1\2026-05-24_12-01-27"#['CH49','CH29']['dead','noise']
    #thisDir = r"Y:\GN26065\260524\sweeping\session1\2026-05-24_13-05-45"#['CH49','CH29']['dead','noise']
    #thisDir = r"Y:\GN26065\260524\choices\session2\2026-05-24_14-09-13"#['CH49','CH29']['dead','noise']
    #thisDir = r"Y:\GN26065\260524\coherence\session1\2026-05-24_15-25-01"#['CH49','CH29']['dead','noise']
    #thisDir = r"Y:\GN26065\260524\spontaneous\session1\2026-05-24_11-32-54"#"CH29" started to become noisy after at least 10 mins
    thisDir = "/Users/chiyu_lee/OpenEphys/GN26042/260412/looming/session1/2026-04-12_14-23-36"
    json_file = "./analysis_methods_dictionary.json"
    ##Time the function
    tic = time.perf_counter()
    raw2si(thisDir, json_file)
    toc = time.perf_counter()
    print(f"it takes {toc-tic:0.4f} seconds to run the main function")
