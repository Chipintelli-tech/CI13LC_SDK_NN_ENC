/**
  ******************************************************************************
  * @文件    noise_energy_estimation.c
  * @版本    V1.0.0
  * @日期    2026-04-29
  * @概要    vad
  ******************************************************************************
  * @注意
  *
  * 版权归chipintelli公司所有，未经允许不得使用或修改
  *
  ******************************************************************************
  */ 
/**
 * @file    noise_energy_estimation.c
 * @brief  噪声估计实现
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <stdbool.h>
#include "ci_audio_wrapfft.h"
#include "ci_log.h"
#include "noise_energy_estimation.h"
#include "../ci_alg_malloc.h"

#define ai_noise_est_version 10001

int get_ai_noise_est_version()
{
    return ai_noise_est_version;
}

void* noise_estimation_init(void *module_config)
{
    noise_estimation_t* noise_estimation_p = (noise_estimation_t*)ci_algbuf_malloc(sizeof(noise_estimation_t));
    noise_estimation_p->noise_en_save = (float*)ci_algbuf_calloc(WIN_MIN_SIZE, sizeof(float));
    noise_estimation_p->win_size_energy = (float*)ci_algbuf_calloc(WIN_SIZE_IDLE, sizeof(float));
    noise_estimation_p->min_engergy = 0.0f;
    noise_estimation_p->noise_energy = LIMIT_ENERGY_MIN;
    noise_estimation_p->save_idx = 0;
    noise_estimation_p->min_smooth_save_idx = 0;
    noise_estimation_p->short_energy = LIMIT_ENERGY_MIN;            // 不平滑的当前帧能量 
    for(int i=0;i<WIN_SIZE_IDLE;i++)
    {
        noise_estimation_p->win_size_energy[i]  = LIMIT_ENERGY_MIN;
    }
    for(int i=0; i<WIN_MIN_SIZE;i++)
    {
        noise_estimation_p->noise_en_save[i] = LIMIT_ENERGY_MIN;
    }
    return noise_estimation_p;
}

/**
 * @brief 计算一帧的能量
 * 
 * @param pcm 一帧的pcm数据集
 * @param en  保存一帧的能量
 * @param len 数据长度
 */
void compute_energy_in_frames(const short * pcm, float *en, uint16_t len)
{
   
    for(int i=0; i<len; i++)
    {
        (*en) += pcm[i]*pcm[i];
        
    }
    // (*en) = (*en)/256.0f;
    return;
}


/**
 * @brief 获取窗口内的最小能量
 * 
 * @param min_en 返回最小能量结果

 */
static void find_min_energy(float *win_size_energy, float * min_en)
{
    float min_en_temp = 250.0f*32768.0f*32768.0f;  // 通用16ms一帧和10ms一帧，16khz采样率
    for(int i=0; i< WIN_SIZE_IDLE; i++)
    {
        if(min_en_temp > win_size_energy[i])
        {
            min_en_temp = win_size_energy[i];
        }
    }
    (*min_en) = min_en_temp;

    return;
}

/**
 * @brief 获取噪声能量
 * 
 * @param energy 当前帧能量
 * @param wrapfft_audio_st 返回估计的噪声能量
 * @return int 
 */
uint8_t frames_cnt = 0;
int noise_estimation(void *handle, float energy , ci_wrapfft_audio *wrapfft_audio_st) 
{
    
    static int32_t tmp_en = 0.0f;
    float energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_FISRT_LOW; 
    static uint8_t cnt_winsize = 0.0f; //用于winsize计数

    noise_estimation_t* noise_estimation_p = (noise_estimation_t *) handle;
    float *noise_en_save = noise_estimation_p->noise_en_save;
    float *win_size_energy = noise_estimation_p->win_size_energy;

    //添加新能量
    if (0==frames_cnt)
    {
        for(int i=0;i<WIN_SIZE_IDLE;i++)
        {
            win_size_energy[i] = energy;
        }

    }
    else
    {
       win_size_energy[noise_estimation_p->save_idx] = energy;
    }

    noise_estimation_p->save_idx++;
    if(noise_estimation_p->save_idx >= WIN_SIZE_IDLE)
    {
        noise_estimation_p->save_idx = 0;
    }

    // 获取最小能量
    /*
    1 min_engergy/noise_energy < 0.3, A = 0.85
    2 
    noise_energy = A * noise_energy + (1-A)*min_engergy;   # noise_energy 初始化10000
    
    
    */


    find_min_energy(win_size_energy, &noise_estimation_p->min_engergy);
    if (noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_FISRT_LOW))
    {
        //噪声环境切换为底噪情况，快速更新
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_FISRT_LOW);  // 1
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_FISRT_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_SECOND_LOW))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_SECOND_LOW);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_SECOND_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_THIRD_LOW))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_THIRD_LOW);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_THIRD_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_FOURTH_LOW))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_FOURTH_LOW);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_FOURTH_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_FIFTH_LOW))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_FIFTH_LOW);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_FIFTH_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_SIXTH_LOW))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_SIXTH_LOW);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_SIXTH_LOW;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_MIND))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_MIND);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_MIND;
    }
    else if(noise_estimation_p->min_engergy < (noise_estimation_p->noise_energy*MIN_ENERGY_HIGH))
    {
        #if DEBUG_ZDT
        mprintf("l_%0.3f ", MIN_ENERGY_HIGH);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_HIGH;
    }
    else
    {
        #if DEBUG_ZDT
        mprintf("l_>%0.3f ", MIN_ENERGY_HIGH);
        #endif
        energy_smooth_factor = MIN_ENERGE_SMOOTH_FACTOR_MUST_HIGH;
        
    }  
    
    noise_estimation_p->noise_energy = energy_smooth_factor * noise_estimation_p->noise_energy + (1-energy_smooth_factor)*noise_estimation_p->min_engergy;

    
    if(noise_estimation_p->noise_energy < LIMIT_ENERGY_MIN)
    {
        noise_estimation_p->noise_energy = LIMIT_ENERGY_MIN;
    }
    
    noise_en_save[noise_estimation_p->min_smooth_save_idx] = noise_estimation_p->noise_energy;
    noise_estimation_p->min_smooth_save_idx++;
    if(noise_estimation_p->min_smooth_save_idx>= WIN_MIN_SIZE)
    {
        noise_estimation_p->min_smooth_save_idx=0;
    }
    float tmp = 0;
    for(int i=0;i<WIN_MIN_SIZE;i++)
    {
        tmp += noise_en_save[i];
    }
    noise_estimation_p->noise_energy  = tmp/WIN_MIN_SIZE;

    wrapfft_audio_st->noise_log_energy  = 10*log10f(noise_estimation_p->noise_energy);

    if (0 == frames_cnt)
    {
        frames_cnt = 1;
    
        noise_estimation_p->short_energy = energy;  //
    }
    else
    {
        noise_estimation_p->short_energy = noise_estimation_p->short_energy * SHORT_ENERGY_FACTOR + (1-SHORT_ENERGY_FACTOR) * energy;   //
    }
      

    #if DEBUG_ZDT
    mprintf("div=%12.4f ", noise_estimation_p->short_energy/noise_estimation_p->noise_energy);  // 用当前帧的pwr/估计的噪声pwr
    mprintf("div=%12.4f ", noise_estimation_p->min_engergy/noise_estimation_p->noise_energy);
    mprintf("energy= %15.0f ",energy);   // 当前帧的能量
    mprintf("noise_estimation_p->noise_energy= %15.0f ",noise_estimation_p->noise_energy);  // 整段语音的噪声能量
    mprintf("min_engergy= %12.0f ",noise_estimation_p->min_engergy);   // 窗口内的最小能量  ~ 近视噪声
    mprintf("\n");
    // mprintf("float_en= %8.5f ",float_en/256);
    #endif
    return 0;

}
   
   
