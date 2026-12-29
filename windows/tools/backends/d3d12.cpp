#define NOMINMAX
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstring>
#include <fstream>
#include <iterator>
#include "common.h"
using Microsoft::WRL::ComPtr;

static void check(HRESULT h, const char *what) { if (FAILED(h)) { printf("%s failed: %08lx\n", what, h); exit(1); } }

ComPtr<ID3D12Device> dev;
ComPtr<ID3D12CommandQueue> queue;
ComPtr<ID3D12Fence> fence;
ComPtr<ID3D12RootSignature> root;
uint64_t ticket = 0;

struct List {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> l;
    List() {
        check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&alloc)), "allocator");
        check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&l)), "list");
    }
    void close() { check(l->Close(), "close"); }
    void run() {        // the list is recorded once and can be sent again and again
        ID3D12CommandList *p = l.Get();
        queue->ExecuteCommandLists(1, &p);
        queue->Signal(fence.Get(), ++ticket);
        while (fence->GetCompletedValue() < ticket) YieldProcessor();
    }
    void barrier() {
        D3D12_RESOURCE_BARRIER b = {};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        l->ResourceBarrier(1, &b);
    }
};

static ComPtr<ID3D12Resource> buffer(size_t size, D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES h = {type};
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = size; d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> r;
    check(dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ :
          type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)), "buffer");
    return r;
}

static void upload(ID3D12Resource *to, const void *from, size_t size) {
    auto up = buffer(size, D3D12_HEAP_TYPE_UPLOAD);
    void *p;
    check(up->Map(0, nullptr, &p), "map");
    memcpy(p, from, size);
    List l;
    l.l->CopyBufferRegion(to, 0, up.Get(), 0, size);
    l.close(); l.run();
}

static ComPtr<ID3D12PipelineState> pipeline(const char *path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    if (!root) check(dev->CreateRootSignature(0, code.data(), code.size(), IID_PPV_ARGS(&root)), "root signature");
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = root.Get(); d.CS = {code.data(), code.size()};
    ComPtr<ID3D12PipelineState> p;
    check(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&p)), path);
    return p;
}

int main() {
    Data d;
    ComPtr<IDXGIFactory6> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "dxgi");
    ComPtr<IDXGIAdapter1> card;
    check(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&card)), "adapter");
    DXGI_ADAPTER_DESC1 info; card->GetDesc1(&info); printf("%ls\n", info.Description);
    check(D3D12CreateDevice(card.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "device");
    D3D12_COMMAND_QUEUE_DESC q = {D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_HIGH};
    check(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "queue");
    check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
    auto gemv = pipeline("build/gemv.dxil"), norm = pipeline("build/norm.dxil");
    auto w = buffer(WBYTES * MATS, D3D12_HEAP_TYPE_DEFAULT), s = buffer(SBYTES * MATS, D3D12_HEAP_TYPE_DEFAULT);
    auto x = buffer(ROWS * 4, D3D12_HEAP_TYPE_DEFAULT), y = buffer(ROWS * 4, D3D12_HEAP_TYPE_DEFAULT), back = buffer(ROWS * 4, D3D12_HEAP_TYPE_READBACK);
    upload(w.Get(), d.w.data(), WBYTES * MATS); upload(s.Get(), d.s.data(), SBYTES * MATS); upload(x.Get(), d.x.data(), COLS * 4);
    auto bind = [&](List &l) {
        l.l->SetComputeRootSignature(root.Get());
        l.l->SetComputeRootShaderResourceView(1, w->GetGPUVirtualAddress());
        l.l->SetComputeRootShaderResourceView(2, s->GetGPUVirtualAddress());
        l.l->SetComputeRootUnorderedAccessView(3, x->GetGPUVirtualAddress());
        l.l->SetComputeRootUnorderedAccessView(4, y->GetGPUVirtualAddress());
    };
    List many, chain, read;
    bind(many); many.l->SetPipelineState(gemv.Get());
    for (uint32_t m = 0; m < MATS; m++) {
        const uint32_t at[4] = {uint32_t(m * WBYTES), uint32_t(m * SBYTES), 0, 0};
        many.l->SetComputeRoot32BitConstants(0, 4, at, 0);
        many.l->Dispatch(ROWS / 32, 1, 1);
        many.barrier();
    }
    many.close();
    bind(chain); chain.l->SetPipelineState(norm.Get());
    for (uint32_t i = 0; i < CHAIN; i++) {
        chain.l->SetComputeRoot32BitConstant(0, i % 2, 2);
        chain.l->Dispatch(1, 1, 1);
        chain.barrier();
    }
    chain.close();
    read.l->CopyBufferRegion(back.Get(), 0, y.Get(), 0, ROWS * 4); read.close();
    const double t = best([&] { many.run(); });
    read.run();
    float *p;
    check(back->Map(0, nullptr, (void **)&p), "map");
    const double e = d.error(MATS - 1, p);
    report("d3d12 4r", t, best([&] { chain.run(); }), e);
}
