#include <stdio.h>
#include "ln_types.h"
int main() {
    printf("sizeof(ln_model_header_t) = %zu\n", sizeof(ln_model_header_t));
    printf("sizeof(ln_op_step_t)      = %zu\n", sizeof(ln_op_step_t));
    printf("sizeof(ln_tensor_desc_t)  = %zu\n", sizeof(ln_tensor_desc_t));
    printf("sizeof(ln_tensor_runtime_t) = %zu\n", sizeof(ln_tensor_runtime_t));
    printf("sizeof(ln_engine_t)       = %zu\n", sizeof(ln_engine_t));
    printf("LN_MAX_OPCODES = %d\n", LN_MAX_OPCODES);
    return 0;
}
