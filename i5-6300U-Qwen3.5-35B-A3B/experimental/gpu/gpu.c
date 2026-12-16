#include "gpu.h"
#include "common.h"
#include "gpu_shaders.h"
#include <vulkan/vulkan.h>

#define MAX_REGIONS 1024
#define MAX_ITEMS 16
#define X_FLOATS (4 * 8192)
#define Y_FLOATS (4 * 262144 + 4 * 65536)

typedef struct {
    const uint8_t *base;
    size_t size;
    VkDeviceMemory mem;
    VkBuffer buf;
    VkDescriptorSet set;
} region_t;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *ptr;
    size_t size;
} hostbuf_t;

struct ik_gpu {
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe[5];
    VkDescriptorPool dpool;
    VkCommandPool cpool;
    VkCommandBuffer cmd;
    VkFence fence;
    region_t *reg;
    int nreg;
    hostbuf_t X, G, Y;
    // current batch
    int ny, cols, nitems;
    size_t yoff[MAX_ITEMS];
    size_t ynext;
    int recording;
    PFN_vkGetMemoryHostPointerPropertiesEXT getHostPtrProps;
};

#define VKC(x)                                                                                                         \
    do {                                                                                                               \
        VkResult _r = (x);                                                                                             \
        if (_r != VK_SUCCESS) {                                                                                        \
            if (verbose) fprintf(stderr, "gpu: %s failed (%d)\n", #x, (int)_r);                                        \
            goto fail;                                                                                                 \
        }                                                                                                              \
    } while (0)

static int find_mem_type(ik_gpu *g, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g->pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}

static int make_hostbuf_ex(ik_gpu *g, hostbuf_t *hb, size_t size, int uncached, int verbose) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VKC(vkCreateBuffer(g->dev, &bi, NULL, &hb->buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g->dev, hb->buf, &mr);
    int mt = -1;
    if (uncached) {
        // device-local, write-combined: fastest for the GPU, written once by the CPU
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(g->pdev, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount && mt < 0; i++)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                mt = (int)i;
    }
    if (mt < 0)
        mt = find_mem_type(g, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt < 0)
        mt = find_mem_type(g, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) goto fail;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = (uint32_t)mt;
    VKC(vkAllocateMemory(g->dev, &ai, NULL, &hb->mem));
    VKC(vkBindBufferMemory(g->dev, hb->buf, hb->mem, 0));
    VKC(vkMapMemory(g->dev, hb->mem, 0, size, 0, &hb->ptr));
    hb->size = size;
    return 0;
fail:
    return -1;
}

static int make_hostbuf(ik_gpu *g, hostbuf_t *hb, size_t size, int verbose);

static int make_hostbuf(ik_gpu *g, hostbuf_t *hb, size_t size, int verbose) {
    return make_hostbuf_ex(g, hb, size, 0, verbose);
}

static int copy_region(ik_gpu *g, region_t *rg, int verbose) {
    hostbuf_t hb = {0};
    if (make_hostbuf_ex(g, &hb, rg->size, 1, verbose)) return -1;
    memcpy(hb.ptr, rg->base, rg->size);
    rg->buf = hb.buf;
    rg->mem = hb.mem;
    return 0;
}

static int import_region(ik_gpu *g, region_t *rg, int verbose) {
    if (getenv("IK_GPU_COPY")) return copy_region(g, rg, verbose);
    VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VKC(g->getHostPtrProps(g->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, rg->base, &hp));
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &eb;
    bi.size = rg->size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VKC(vkCreateBuffer(g->dev, &bi, NULL, &rg->buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(g->dev, rg->buf, &mr);
    int mt = find_mem_type(g, hp.memoryTypeBits & mr.memoryTypeBits, 0);
    if (mt < 0) goto fail;
    VkImportMemoryHostPointerInfoEXT imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = (void *)rg->base;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp;
    ai.allocationSize = rg->size;
    ai.memoryTypeIndex = (uint32_t)mt;
    VKC(vkAllocateMemory(g->dev, &ai, NULL, &rg->mem));
    VKC(vkBindBufferMemory(g->dev, rg->buf, rg->mem, 0));
    return 0;
fail:
    return -1;
}

ik_gpu *ik_gpu_create(const uint8_t *map, size_t map_size, const uint64_t *toff, const uint64_t *tsize, int nt,
                      int verbose) {
    (void)map_size;
    ik_gpu *g = ik_calloc(sizeof(*g));
    g->reg = ik_calloc(sizeof(region_t) * MAX_REGIONS);
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "ik";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VKC(vkCreateInstance(&ici, NULL, &g->inst));
    uint32_t n = 8;
    VkPhysicalDevice devs[8];
    VKC(vkEnumeratePhysicalDevices(g->inst, &n, devs));
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g->pdev = devs[i];
            if (verbose) fprintf(stderr, "gpu: using %s\n", p.deviceName);
            break;
        }
    }
    if (!g->pdev) goto fail;
    uint32_t nq = 8;
    VkQueueFamilyProperties qf[8];
    vkGetPhysicalDeviceQueueFamilyProperties(g->pdev, &nq, qf);
    g->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            g->qfam = i;
            break;
        }
    if (g->qfam == UINT32_MAX) goto fail;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = g->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char *exts[] = {"VK_EXT_external_memory_host", "VK_KHR_external_memory"};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = exts;
    VKC(vkCreateDevice(g->pdev, &dci, NULL, &g->dev));
    vkGetDeviceQueue(g->dev, g->qfam, 0, &g->queue);
    g->getHostPtrProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(g->dev, "vkGetMemoryHostPointerPropertiesEXT");
    if (!g->getHostPtrProps) goto fail;

    // one region per selected tensor (the GPU heap is smaller than the model,
    // so only the tensors that run on the GPU are imported)
    IK_CHECK(nt <= MAX_REGIONS, "too many gpu tensors");
    size_t total = 0;
    for (int i = 0; i < nt; i++) {
        g->reg[i].base = map + (toff[i] & ~(size_t)4095);
        g->reg[i].size = ((toff[i] + tsize[i] + 4095) & ~(size_t)4095) - (toff[i] & ~(size_t)4095);
        total += g->reg[i].size;
    }
    g->nreg = nt;
    for (int i = 0; i < g->nreg; i++)
        if (import_region(g, &g->reg[i], verbose)) {
            if (verbose) fprintf(stderr, "gpu: cannot import model memory region %d\n", i);
            goto fail;
        }
    if (make_hostbuf(g, &g->X, X_FLOATS * 4, verbose) || make_hostbuf(g, &g->G, X_FLOATS / 16 * 4, verbose) ||
        make_hostbuf(g, &g->Y, (size_t)Y_FLOATS * 4, verbose))
        goto fail;

    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < 4; i++) {
        b[i] = (VkDescriptorSetLayoutBinding){0};
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 4;
    dl.pBindings = b;
    VKC(vkCreateDescriptorSetLayout(g->dev, &dl, NULL, &g->dsl));
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 28};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &g->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VKC(vkCreatePipelineLayout(g->dev, &pli, NULL, &g->pl));
    const uint32_t *code[5] = {NULL, spv_matvec_q4_ny1, spv_matvec_q4_ny2, spv_matvec_q4_ny3, spv_matvec_q4_ny4};
    size_t sizes[5] = {0, sizeof spv_matvec_q4_ny1, sizeof spv_matvec_q4_ny2, sizeof spv_matvec_q4_ny3,
                       sizeof spv_matvec_q4_ny4};
    for (int k = 1; k <= 4; k++) {
        VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizes[k];
        smi.pCode = code[k];
        VkShaderModule sm;
        VKC(vkCreateShaderModule(g->dev, &smi, NULL, &sm));
        VkComputePipelineCreateInfo cpi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm;
        cpi.stage.pName = "main";
        cpi.layout = g->pl;
        VKC(vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g->pipe[k]));
        vkDestroyShaderModule(g->dev, sm, NULL);
    }
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * MAX_REGIONS};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = MAX_REGIONS;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VKC(vkCreateDescriptorPool(g->dev, &dpi, NULL, &g->dpool));
    for (int i = 0; i < g->nreg; i++) {
        VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = g->dpool;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &g->dsl;
        VKC(vkAllocateDescriptorSets(g->dev, &dai, &g->reg[i].set));
        VkDescriptorBufferInfo bis[4] = {{g->reg[i].buf, 0, VK_WHOLE_SIZE},
                                         {g->X.buf, 0, VK_WHOLE_SIZE},
                                         {g->G.buf, 0, VK_WHOLE_SIZE},
                                         {g->Y.buf, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[4];
        for (int k = 0; k < 4; k++) {
            w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w[k].dstSet = g->reg[i].set;
            w[k].dstBinding = k;
            w[k].descriptorCount = 1;
            w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[k].pBufferInfo = &bis[k];
        }
        vkUpdateDescriptorSets(g->dev, 4, w, 0, NULL);
    }
    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = g->qfam;
    VKC(vkCreateCommandPool(g->dev, &cpci, NULL, &g->cpool));
    VkCommandBufferAllocateInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = g->cpool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VKC(vkAllocateCommandBuffers(g->dev, &cbi, &g->cmd));
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKC(vkCreateFence(g->dev, &fci, NULL, &g->fence));
    if (verbose) fprintf(stderr, "gpu: imported %d tensors (%.2f GiB) zero-copy\n", g->nreg, total / 1073741824.0);
    return g;
fail:
    ik_gpu_destroy(g);
    return NULL;
}

void ik_gpu_destroy(ik_gpu *g) {
    if (!g) return;
    if (g->dev) {
        vkDeviceWaitIdle(g->dev);
        if (g->fence) vkDestroyFence(g->dev, g->fence, NULL);
        if (g->cpool) vkDestroyCommandPool(g->dev, g->cpool, NULL);
        if (g->dpool) vkDestroyDescriptorPool(g->dev, g->dpool, NULL);
        for (int k = 0; k < 5; k++)
            if (g->pipe[k]) vkDestroyPipeline(g->dev, g->pipe[k], NULL);
        if (g->pl) vkDestroyPipelineLayout(g->dev, g->pl, NULL);
        if (g->dsl) vkDestroyDescriptorSetLayout(g->dev, g->dsl, NULL);
        hostbuf_t *hb[3] = {&g->X, &g->G, &g->Y};
        for (int k = 0; k < 3; k++) {
            if (hb[k]->buf) vkDestroyBuffer(g->dev, hb[k]->buf, NULL);
            if (hb[k]->mem) vkFreeMemory(g->dev, hb[k]->mem, NULL);
        }
        for (int i = 0; i < g->nreg; i++) {
            if (g->reg[i].buf) vkDestroyBuffer(g->dev, g->reg[i].buf, NULL);
            if (g->reg[i].mem) vkFreeMemory(g->dev, g->reg[i].mem, NULL);
        }
        vkDestroyDevice(g->dev, NULL);
    }
    if (g->inst) vkDestroyInstance(g->inst, NULL);
    free(g->reg);
    free(g);
}

int ik_gpu_begin(ik_gpu *g, const float *x, int ny, int cols) {
    if (ny < 1 || ny > 4 || cols % 256 || (size_t)ny * cols > X_FLOATS) return -1;
    memcpy(g->X.ptr, x, sizeof(float) * ny * cols);
    float *gs = g->G.ptr;
    const int ng = cols / 64;
    for (int j = 0; j < ny; j++)
        for (int k = 0; k < ng; k++) {
            const float *p = x + (size_t)j * cols + 64 * k;
            float s = 0;
            for (int i = 0; i < 64; i++) s += p[i];
            gs[j * ng + k] = s;
        }
    g->ny = ny;
    g->cols = cols;
    g->nitems = 0;
    g->ynext = 0;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(g->cmd, 0);
    vkBeginCommandBuffer(g->cmd, &bi);
    vkCmdBindPipeline(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->pipe[ny]);
    g->recording = 1;
    return 0;
}

int ik_gpu_add_q4(ik_gpu *g, const uint8_t *w, int rows, size_t row_bytes) {
    if (!g->recording || g->nitems >= MAX_ITEMS) return -1;
    int ri = -1;
    for (int i = 0; i < g->nreg; i++)
        if (w >= g->reg[i].base && w + (size_t)rows * row_bytes <= g->reg[i].base + g->reg[i].size) ri = i;
    if (ri < 0 || (size_t)(w - g->reg[ri].base) % 4) return -1;
    size_t need = (size_t)g->ny * rows;
    if (g->ynext + need > (size_t)Y_FLOATS) return -1;
    vkCmdBindDescriptorSets(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->pl, 0, 1, &g->reg[ri].set, 0, NULL);
    uint32_t pc[7] = {(uint32_t)rows,
                      (uint32_t)g->cols,
                      (uint32_t)g->ny,
                      (uint32_t)((size_t)(w - g->reg[ri].base) / 4),
                      (uint32_t)(row_bytes / 4),
                      (uint32_t)rows,
                      (uint32_t)g->ynext};
    vkCmdPushConstants(g->cmd, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(g->cmd, (uint32_t)((rows + IK_GPU_ROWS_PER_WG - 1) / IK_GPU_ROWS_PER_WG), 1, 1);
    g->yoff[g->nitems] = g->ynext;
    g->ynext += need;
    return g->nitems++;
}

void ik_gpu_run(ik_gpu *g) {
    if (!g->recording) return;
    vkEndCommandBuffer(g->cmd);
    g->recording = 0;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &g->cmd;
    vkResetFences(g->dev, 1, &g->fence);
    VkResult r1 = vkQueueSubmit(g->queue, 1, &si, g->fence);
    VkResult r2 = vkWaitForFences(g->dev, 1, &g->fence, VK_TRUE, UINT64_MAX);
    if (r1 != VK_SUCCESS || r2 != VK_SUCCESS) IK_DIE("gpu: submit failed (%d / %d)", (int)r1, (int)r2);
}

const float *ik_gpu_result(ik_gpu *g, int h) { return (const float *)g->Y.ptr + g->yoff[h]; }

double ik_gpu_submit_latency(ik_gpu *g) {
    double t = ik_time();
    for (int i = 0; i < 50; i++) {
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetCommandBuffer(g->cmd, 0);
        vkBeginCommandBuffer(g->cmd, &bi);
        g->recording = 1;
        ik_gpu_run(g);
    }
    return (ik_time() - t) / 50;
}
