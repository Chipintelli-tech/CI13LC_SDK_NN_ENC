#ifndef AI_DENOISE_API_RTC_H
#define AI_DENOISE_API_RTC_H


#include <stdio.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C"{
#endif

typedef struct
{
	int denoise_mode; 
	int denoise_version;  
	bool denoise_beta_adaptive_mode; 
	float denoise_beta;
	float denoise_ratio_upper_limit;
	float denoise_ratio_lower_limit;
	float denoise_energy_highest_thr;
	float denoise_energy_lowest_thr;
}nn_denoise_param_config_t;

typedef struct
{
	bool noise_est_debug;
}noise_est_config_t;

int ci_nn_denoise_version( void );
void* ci_nn_denoise_create(void* module_config);


void ci_ai_denoise_npu_init(void);

void ci_nn_denoise_set_enable(int enable);

#ifdef __cplusplus
}
#endif
#endif