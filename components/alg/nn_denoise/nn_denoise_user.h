#ifndef __NN_DENOISE_USER_H__
#define __NN_DENOISE_USER_H__

typedef struct
{
	bool noise_est_debug;
}noise_est_config_t;

typedef struct
{
	int denoise_mode; 
	int denoise_version; 
	float denoise_beta;
	float denoise_ratio_upper_limit;
	float denoise_ratio_lower_limit;
	bool denoise_beta_adaptive_mode; 
	float denoise_highest_ratio;
	float denoise_sec_highest_ratio;
    float denoise_sec_lowest_ratio;
    float denoise_lowest_ratio;
	float denoise_energy_highest_thr;
	float denoise_energy_sec_highest_thr;
    float denoise_energy_sec_lowest_thr;
	float denoise_energy_lowest_thr;
    float denoise_beta_enable_thr;
}nn_denoise_param_config_t;

#endif