# FFT Common Interfaces

<!-- md-trans-meta sourceCommit=cc624cb911fb7f15fd153fbb95bbad1e3d963968 translatedAt=2026-09-07T14:06:32.175Z pushedAt=2026-09-11T12:35:55.590Z -->

- **asdFftCreate**

    Function description: Registers an FFT handle.\
    Function prototype: AspbStatus asdFftCreate(asdFftHandle &handle)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Output</td>
      <td>Receives the newly created FFT handle.</td>
    </tr>
  </tbody>
    </table>

- **asdFftSetStream**

    Function description: Binds an NPU execution stream.\
    Function prototype: AspbStatus asdFftSetStream(asdFftHandle handle, void *stream)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftSetStream</code> API.</td>
    </tr>
    <tr>
      <td>stream (void *)</td>
      <td>Input</td>
      <td>Pointer to the stream object.</td>
    </tr>
  </tbody>
    </table>

- **asdFftDestroy**

    Function description: Destroys the handle and releases the space occupied by the handle.\
    Function prototype: AspbStatus asdFftDestroy(asdFftHandle handle)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftDestroy</code> API.</td>
    </tr>
  </tbody>
    </table>

- **asdFftGetWorkspaceSize**

    Function description: Computes the required device workspace size in bytes for the current plan.\
    Function prototype: AspbStatus asdFftGetWorkspaceSize(asdFftHandle handle, size_t &workSize)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftGetWorkspaceSize</code> API.</td>
    </tr>
    <tr>
      <td>workSize (size_t &)</td>
      <td>Output</td>
      <td>Receives the required workspace size in bytes.</td>
    </tr>
  </tbody>
    </table>

- **asdFftSetWorkspace**

    Function description: Binds the workspace used by the FFT computation to the current handle.\
    Function prototype: AspbStatus asdFftSetWorkspace(asdFftHandle handle, void *workspace)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftSetWorkspace</code> API.</td>
    </tr>
    <tr>
      <td>workspace (void *)</td>
      <td>Input</td>
      <td>Caller-owned device scratch buffer. Allocate at least the size returned by <code>asdFftGetWorkspaceSize</code> and keep it alive until work queued on the bound stream completes. This buffer is temporary scratch, not an FFT output.</td>
    </tr>
  </tbody>
    </table>

- **asdFftSynchronize**

    Function description: Synchronizes the NPU status.\
    Function prototype: AspbStatus asdFftSynchronize(asdFftHandle handle)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftSynchronize</code> API.</td>
    </tr>
  </tbody>
    </table>

- **`asdFftGetType`**

    Function description: Returns the type of FFT computation bound to the current handle, including ASCEND_FFT_C2C, ASCEND_FFT_C2R, and ASCEND_FFT_R2C.\
    Function prototype: AspbStatus asdFftGetType(asdFftHandle handle, asdFftType &fftType)\
    **Parameter description:**
    <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>handle (asdFftHandle)</td>
      <td>Input</td>
      <td>Handle of the <code>asdFftGetType</code> API.</td>
    </tr>
    <tr>
      <td>fftType (asdFftType)</td>
      <td>Output</td>
      <td>Receives the FFT type bound to the handle.</td>
    </tr>
  </tbody>
    </table>
