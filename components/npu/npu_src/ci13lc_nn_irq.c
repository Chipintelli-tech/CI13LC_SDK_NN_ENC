#include "ci13lc_npu_irq.h"


volatile bool npu_load_down_flag = false;

void npu_wait_load_w_done(void)
{
    while(!npu_load_down_flag);
    npu_load_down_flag = false;
}

/**
 * @brief npu w load完成
 * 
 */
void NPU_IRQHandler(void)
{
    uint32_t res_int = npu_csr_rd(NPU_REG_INTSTATUS);
	if(res_int & (1 << NPU_IRQ_LOAD_W_DONE))
	{
		ci_logdebug(LOG_CINN, "NPU load finish int\n");
		npu_csr_wr(NPU_REG_INTCLR, 1 << NPU_IRQ_LOAD_W_DONE);
		npu_load_down_flag = true;
	}

	if(res_int & (1 << NPU_IRQ_TIMEOUT_ERR))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_TIMEOUT_ERR);
		ci_logerr(LOG_CINN, "NPU timeout err int\n");
	}

	if(res_int & (1 << NPU_IRQ_CNN_CAL_DONE))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_CNN_CAL_DONE);
		// ci_loginfo(LOG_CINN, "NPU cnn cal done int\n");
	}

	if(res_int & (1 << NPU_IRQ_NICE_BUSY_ERR))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_NICE_BUSY_ERR);
		ci_logerr(LOG_CINN, "NPU cnn nice err int\n");
	}

	if(res_int & (1 << NPU_IRQ_INSTR_ERR))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_INSTR_ERR);
		ci_logerr(LOG_CINN, "NPU instr err int\n");
	}

	if(res_int & (1 << NPU_IRQ_EXP_OVERFLOW_ERR))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_EXP_OVERFLOW_ERR);
        if(ciss_get(CI_SS_NN_PRINT))
        {
		    ci_logerr(LOG_CINN, "NPU exp overflow err int\n");
        }
	}

	if(res_int & (1 << NPU_IRQ_LN_OVERFLOW_ERR))
	{
		npu_csr_wr(NPU_REG_INTCLR,1<<NPU_IRQ_LN_OVERFLOW_ERR);
        if(ciss_get(CI_SS_NN_PRINT))
        {
            ci_logerr(LOG_CINN, "NPU ln overflow err int\n");
        }
	}
    
}