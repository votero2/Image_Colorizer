import { useState } from "react";
import axios from 'axios'
import './App.css'

function App() {
  const [image, setImage] = useState(null)
  const [preview, setPreview] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const handleUpload = (e) => {
    const file = e.target.files[0]
    setImage(file)
    setPreview(URL.createObjectURL(file))
  }

  const handleColorize = async () =>{
    if(!image) return
    setLoading(true)

    const formData = new FormData()
    formData.append('file',image)

    try{
      const response = await axios.post(
        'http://localhost:8000/colorize',
        formData,
        {responseType:'blob'}
      )

      const url = URL.createObjectURL(response.data)
      setResult(url)
    }catch(error){
      console.error('Error:', error)
    }
    setLoading(false)
  }
  return (
    <div className="container">
      <h1>Image Colorizer</h1>
      <p className="subtitle">Transform black & white image into color using AI</p>
      <div className="upload-area">
        <label className="upload-label">
          Click to upload a grayscale image
        <input 
        type = "file"
        accept="image/*"
        onChange={handleUpload}
        />
        </label>
      </div>
      
      <br/>
      <button
      className="button"
      onClick={handleColorize}
      disabled={!image || loading}
      >
         {loading ? 'Colorizing...' : 'Colorize Image'}
      </button>

      <div className="images-container">
      {
        preview && (
          <div className="image-box">
            <h3>Original (Grayscale)</h3>
            <img src={preview} alt="original" width={256} />
          </div>
        )
      }

      {result && (
        <div className="image-box">
          <h3>Colorized Result</h3>
          <img src={result} alt="colorized" width={256}/>
        </div>
      )}
    </div>
    </div>
  );
}

export default App;
